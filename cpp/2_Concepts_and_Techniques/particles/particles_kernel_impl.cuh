/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/*
 * CUDA particle system kernel code.
 */

#ifndef _PARTICLES_KERNEL_H_
#define _PARTICLES_KERNEL_H_

#include <cooperative_groups.h>
#include <math.h>
#include <stdio.h>

#include "thrust/device_ptr.h"
#include "thrust/for_each.h"
#include "thrust/iterator/zip_iterator.h"
#include "thrust/sort.h"

// for cuda::std::get
#include <cuda/std/utility>

namespace cg = cooperative_groups;
#include "helper_math.h"
#include "math_constants.h"
#include "particles_kernel.cuh"

// simulation parameters in constant memory
__constant__ SimParams cudaParams;

struct integrate_functor
{
    float deltaTime;

    __host__ __device__ integrate_functor(float delta_time)
        : deltaTime(delta_time)
    {
    }

    template <typename Tuple> __device__ void operator()(Tuple t)
    {
        volatile float4 posData = cuda::std::get<0>(t);
        volatile float4 velData = cuda::std::get<1>(t);
        float3          pos     = make_float3(posData.x, posData.y, posData.z);
        float3          vel     = make_float3(velData.x, velData.y, velData.z);

        vel += cudaParams.gravity * deltaTime;
        vel *= cudaParams.globalDamping;

        // new position = old position + velocity * deltaTime
        pos += vel * deltaTime;

// set this to zero to disable collisions with cube sides
#if 1

        if (pos.x > 1.0f - cudaParams.particleRadius) {
            pos.x = 1.0f - cudaParams.particleRadius;
            vel.x *= cudaParams.boundaryDamping;
        }

        if (pos.x < -1.0f + cudaParams.particleRadius) {
            pos.x = -1.0f + cudaParams.particleRadius;
            vel.x *= cudaParams.boundaryDamping;
        }

        if (pos.y > 1.0f - cudaParams.particleRadius) {
            pos.y = 1.0f - cudaParams.particleRadius;
            vel.y *= cudaParams.boundaryDamping;
        }

        if (pos.z > 1.0f - cudaParams.particleRadius) {
            pos.z = 1.0f - cudaParams.particleRadius;
            vel.z *= cudaParams.boundaryDamping;
        }

        if (pos.z < -1.0f + cudaParams.particleRadius) {
            pos.z = -1.0f + cudaParams.particleRadius;
            vel.z *= cudaParams.boundaryDamping;
        }

#endif

        if (pos.y < -1.0f + cudaParams.particleRadius) {
            pos.y = -1.0f + cudaParams.particleRadius;
            vel.y *= cudaParams.boundaryDamping;
        }

        // store new position and velocity
        cuda::std::get<0>(t) = make_float4(pos, posData.w);
        cuda::std::get<1>(t) = make_float4(vel, velData.w);
    }
};

// calculate position in uniform grid
__device__ int3 calcGridPos(float3 p)
{
    int3 gridPos;
    gridPos.x = floorf((p.x - cudaParams.worldOrigin.x) / cudaParams.cellSize.x);
    gridPos.y = floorf((p.y - cudaParams.worldOrigin.y) / cudaParams.cellSize.y);
    gridPos.z = floorf((p.z - cudaParams.worldOrigin.z) / cudaParams.cellSize.z);
    return gridPos;
}

// calculate address in grid from position (clamping to edges)
__device__ uint calcGridHash(int3 gridPos)
{
    gridPos.x = gridPos.x & (cudaParams.gridSize.x - 1); // wrap grid, assumes size is power of 2
    gridPos.y = gridPos.y & (cudaParams.gridSize.y - 1);
    gridPos.z = gridPos.z & (cudaParams.gridSize.z - 1);
    return __umul24(__umul24(gridPos.z, cudaParams.gridSize.y), cudaParams.gridSize.x)
         + __umul24(gridPos.y, cudaParams.gridSize.x) + gridPos.x;
}

// calculate grid hash value for each particle
__global__ void calcHashD(uint   *gridParticleHash,  // output
                          uint   *gridParticleIndex, // output
                          float4 *pos,               // input: positions
                          uint    numParticles)
{
    uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;

    if (index >= numParticles)
        return;

    volatile float4 p = pos[index];

    // get address in grid
    int3 gridPos = calcGridPos(make_float3(p.x, p.y, p.z));
    uint hash    = calcGridHash(gridPos);

    // store grid hash and particle index
    gridParticleHash[index]  = hash;
    gridParticleIndex[index] = index;
}

// rearrange particle data into sorted order, and find the start of each cell
// in the sorted hash array
__global__ void reorderDataAndFindCellStartD(uint   *cellStart,         // output: cell start index
                                             uint   *cellEnd,           // output: cell end index
                                             float4 *sortedPos,         // output: sorted positions
                                             float4 *sortedVel,         // output: sorted velocities
                                             uint   *gridParticleHash,  // input: sorted grid hashes
                                             uint   *gridParticleIndex, // input: sorted particle indices
                                             float4 *oldPos,            // input: sorted position array
                                             float4 *oldVel,            // input: sorted velocity array
                                             uint    numParticles)
{
    // Handle to thread block group
    cg::thread_block       cta = cg::this_thread_block();
    extern __shared__ uint sharedHash[]; // blockSize + 1 elements
    uint                   index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;

    uint hash;

    // handle case when no. of particles not multiple of block size
    if (index < numParticles) {
        hash = gridParticleHash[index];

        // Load hash data into shared memory so that we can look
        // at neighboring particle's hash value without loading
        // two hash values per thread
        sharedHash[threadIdx.x + 1] = hash;

        if (index > 0 && threadIdx.x == 0) {
            // first thread in block must load neighbor particle hash
            sharedHash[0] = gridParticleHash[index - 1];
        }
    }

    cg::sync(cta);

    if (index < numParticles) {
        // If this particle has a different cell index to the previous
        // particle then it must be the first particle in the cell,
        // so store the index of this particle in the cell.
        // As it isn't the first particle, it must also be the cell end of
        // the previous particle's cell

        if (index == 0 || hash != sharedHash[threadIdx.x]) {
            cellStart[hash] = index;

            if (index > 0)
                cellEnd[sharedHash[threadIdx.x]] = index;
        }

        if (index == numParticles - 1) {
            cellEnd[hash] = index + 1;
        }

        // Now use the sorted index to reorder the pos and vel data
        uint   sortedIndex = gridParticleIndex[index];
        float4 pos         = oldPos[sortedIndex];
        float4 vel         = oldVel[sortedIndex];

        sortedPos[index] = pos;
        sortedVel[index] = vel;
    }
}

// collide two spheres using DEM method
__device__ float3
collideSpheres(float3 posA, float3 posB, float3 velA, float3 velB, float radiusA, float radiusB, float attraction)
{
    // calculate relative position
    float3 relPos = posB - posA;

    float dist        = length(relPos);
    float collideDist = radiusA + radiusB;

    float3 force = make_float3(0.0f);

    if (dist < collideDist) {
        float3 norm = relPos / dist;

        // relative velocity
        float3 relVel = velB - velA;

        // relative tangential velocity
        float3 tanVel = relVel - (dot(relVel, norm) * norm);

        // spring force
        force = -cudaParams.spring * (collideDist - dist) * norm;
        // dashpot (damping) force
        force += cudaParams.damping * relVel;
        // tangential shear force
        force += cudaParams.shear * tanVel;
        // attraction
        force += attraction * relPos;
    }

    return force;
}

// collide a particle against all other particles in a given cell
__device__ float3 collideCell(int3    gridPos,
                              uint    index,
                              float3  pos,
                              float3  vel,
                              float4 *oldPos,
                              float4 *oldVel,
                              uint   *cellStart,
                              uint   *cellEnd)
{
    uint gridHash = calcGridHash(gridPos);

    // get start of bucket for this cell
    uint startIndex = cellStart[gridHash];

    float3 force = make_float3(0.0f);

    if (startIndex != 0xffffffff) // cell is not empty
    {
        // iterate over particles in this cell
        uint endIndex = cellEnd[gridHash];

        for (uint j = startIndex; j < endIndex; j++) {
            if (j != index) // check not colliding with self
            {
                float3 pos2 = make_float3(oldPos[j]);
                float3 vel2 = make_float3(oldVel[j]);

                // collide two spheres
                force += collideSpheres(
                    pos, pos2, vel, vel2, cudaParams.particleRadius, cudaParams.particleRadius, cudaParams.attraction);
            }
        }
    }

    return force;
}

__global__ void collideD(float4 *newVel,            // output: new velocity
                         float4 *oldPos,            // input: sorted positions
                         float4 *oldVel,            // input: sorted velocities
                         uint   *gridParticleIndex, // input: sorted particle indices
                         uint   *cellStart,
                         uint   *cellEnd,
                         uint    numParticles)
{
    uint index = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;

    if (index >= numParticles)
        return;

    // read particle data from sorted arrays
    float3 pos = make_float3(oldPos[index]);
    float3 vel = make_float3(oldVel[index]);

    // get address in grid
    int3 gridPos = calcGridPos(pos);

    // examine neighbouring cells
    float3 force = make_float3(0.0f);

    for (int z = -1; z <= 1; z++) {
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                int3 neighbourPos = gridPos + make_int3(x, y, z);
                force += collideCell(neighbourPos, index, pos, vel, oldPos, oldVel, cellStart, cellEnd);
            }
        }
    }

    // collide with cursor sphere
    force += collideSpheres(pos,
                            cudaParams.colliderPos,
                            vel,
                            make_float3(0.0f, 0.0f, 0.0f),
                            cudaParams.particleRadius,
                            cudaParams.colliderRadius,
                            0.0f);

    // write new velocity back to original unsorted location
    uint originalIndex    = gridParticleIndex[index];
    newVel[originalIndex] = make_float4(vel + force, 0.0f);
}

// =======================================================================================
// Step 2 - caching delle particelle vicine
//
// In collideD ogni thread legge da global memory le particelle delle 27 celle vicine.
// Thread consecutivi di un blocco hanno particelle ordinate per cella, quindi vicine nello
// spazio: le loro celle vicine coincidono in gran parte e la stessa particella viene letta
// da molti thread del blocco (e da blocchi diversi). Le due varianti seguenti sfruttano
// questo riuso in due modi diversi:
//  - ldg:  lascia il riuso alla cache hardware, ma passa per la read-only data cache;
//  - smem: il blocco copia una volta in shared memory le particelle che gli servono
//          e i thread le rileggono da li' (cache gestita via software).
// Entrambe sommano le forze nello stesso ordine di collideD, quindi danno lo stesso
// risultato bit a bit: cambia solo da dove arrivano i dati.
// =======================================================================================

// ---------------------------------------------------------------------------------------
// Variante "ldg": stesso algoritmo di collideD con i puntatori in sola lettura marcati
// const __restrict__ e letti con __ldg [Lez03 parte4 - linee guida: "per dati che saranno
// solo letti, utilizzare read-only data-cache tramite __ldg"]. __restrict__ garantisce al
// compilatore che gli array non si sovrappongono a newVel, per cui i caricamenti possono
// essere emessi come LDG non coerenti (cache L1/texture), senza dover tenere conto delle
// scritture del kernel.
// ---------------------------------------------------------------------------------------
__device__ float3 collideCellLdg(int3                         gridPos,
                                 uint                         index,
                                 float3                       pos,
                                 float3                       vel,
                                 const float4 *__restrict__ oldPos,
                                 const float4 *__restrict__ oldVel,
                                 const uint *__restrict__   cellStart,
                                 const uint *__restrict__   cellEnd)
{
    uint gridHash   = calcGridHash(gridPos);
    uint startIndex = __ldg(&cellStart[gridHash]);

    float3 force = make_float3(0.0f);

    if (startIndex != 0xffffffff) {
        uint endIndex = __ldg(&cellEnd[gridHash]);

        for (uint j = startIndex; j < endIndex; j++) {
            if (j != index) {
                float3 pos2 = make_float3(__ldg(&oldPos[j]));
                float3 vel2 = make_float3(__ldg(&oldVel[j]));

                force += collideSpheres(
                    pos, pos2, vel, vel2, cudaParams.particleRadius, cudaParams.particleRadius, cudaParams.attraction);
            }
        }
    }

    return force;
}

__global__ void collideLdgD(float4 *__restrict__       newVel,
                            const float4 *__restrict__ oldPos,
                            const float4 *__restrict__ oldVel,
                            const uint *__restrict__   gridParticleIndex,
                            const uint *__restrict__   cellStart,
                            const uint *__restrict__   cellEnd,
                            uint                       numParticles)
{
    uint index = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;

    if (index >= numParticles)
        return;

    float3 pos = make_float3(__ldg(&oldPos[index]));
    float3 vel = make_float3(__ldg(&oldVel[index]));

    int3   gridPos = calcGridPos(pos);
    float3 force   = make_float3(0.0f);

    for (int z = -1; z <= 1; z++) {
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                int3 neighbourPos = gridPos + make_int3(x, y, z);
                force += collideCellLdg(neighbourPos, index, pos, vel, oldPos, oldVel, cellStart, cellEnd);
            }
        }
    }

    force += collideSpheres(pos,
                            cudaParams.colliderPos,
                            vel,
                            make_float3(0.0f, 0.0f, 0.0f),
                            cudaParams.particleRadius,
                            cudaParams.colliderRadius,
                            0.0f);

    uint originalIndex    = __ldg(&gridParticleIndex[index]);
    newVel[originalIndex] = make_float4(vel + force, 0.0f);
}

// ---------------------------------------------------------------------------------------
// Variante "smem": shared memory come cache gestita via software [Lez03 parte3c - Shared
// Memory; Lez03 parte8 - trasposta con shared memory, stessa idea di tiling].
//
// Quali particelle servono al blocco. Le particelle sono ordinate per hash di cella
// h = (z * gy + y) * gx + x, quindi il blocco copre un intervallo di celle [h0, h1]
// (cella della prima e dell'ultima particella del blocco). Il vicino (dx, dy, dz) di una
// cella h ha hash h + dz*gx*gy + dy*gx + dx, per cui, fissati dz e dy, tutti i vicini
// delle celle del blocco cadono nella striscia di hash
//     [h0 + dz*gx*gy + dy*gx - 1,  h1 + dz*gx*gy + dy*gx + 1].
// Poiche' le particelle sono ordinate per hash, ogni striscia di celle corrisponde a un
// intervallo CONTIGUO di particelle, che si trova con una ricerca binaria sull'array degli
// hash ordinati. Il blocco copia quindi 9 strisce contigue (una per coppia dz, dy) di
// posizioni e velocita': letture consecutive da thread consecutivi, cioe' accessi
// coalescenti [Lez03 parte3b - Coalesced Access alla Global Memory].
// (Una prima versione usava 3 strisce, una per dz, da [h0 + dz*gx*gy - gx - 1] a
// [h1 + dz*gx*gy + gx + 1]: e' piu' semplice ma include quasi due righe intere di celle
// che non servono, e a densita' alta non stava quasi mai in shared memory.)
//
// Fasi del kernel, separate da barrier di blocco [Lez03 parte3c - __syncthreads per
// evitare race condition sulla shared memory]:
//  1. 18 thread calcolano con ricerca binaria gli estremi delle 9 strisce;
//  2. il thread 0 calcola gli offset in shared memory e se le strisce ci stanno;
//  3. tutti i thread copiano le strisce in shared memory (loop con passo blockDim.x);
//  4. ogni thread calcola le forze sulla propria particella leggendo da shared memory.
// La barrier tra 3 e 4 e' indispensabile: un thread legge particelle copiate da altri.
//
// Dimensione e occupancy. La shared memory e' allocata dinamicamente [Lez03 parte3c -
// Allocazione dinamica] con capacita' fissa (capacity posizioni, 16 byte l'una). Le 9
// strisce contengono circa 9 * blockDim particelle qualunque sia la densita' (se la
// densita' raddoppia il blocco copre meta' delle celle, ma ogni cella ha il doppio delle
// particelle); se non ci stanno il blocco legge da global memory come collideD
// (fallback). Piu' capacita' significa meno fallback ma meno blocchi residenti per SM;
// inoltre su Ampere L1 e shared memory condividono la stessa memoria fisica [Lez03
// parte3a], quindi la shared memory sottrae spazio alla cache L1 usata dalle altre letture.
//
// Celle "avvolte". calcGridHash avvolge la griglia ai bordi (la cella x = -1 diventa
// x = gx - 1): queste celle possono cadere fuori dalle strisce. Per non sbagliare il
// controllo si fa sugli indici delle particelle: una cella si legge da shared memory solo
// se tutto il suo intervallo [start, end) e' dentro la striscia copiata, altrimenti da
// global memory.
//
// Solo posizioni in shared memory. Una prima versione copiava posizioni e velocita'
// (32 byte per particella, circa 9 * 32 = 288 byte per thread): con blocchi da 128 thread
// entravano solo 2 blocchi per SM e Nsight Compute misurava il 14% di warp attivi contro
// il 69% di collideD, che inoltre ha gia' il 73% di hit rate in L1. La velocita' del vicino
// serve pero' solo se le due sfere si toccano (dist < 2r), cioe' per pochi vicini su ~30:
// la si legge da global memory solo in quel caso, e la shared memory per thread si dimezza.
// Il controllo dist < 2r e' lo stesso di collideSpheres, quindi il risultato non cambia.
//
// Bank conflict [Lez03 parte3c]: i thread di un warp leggono particelle diverse (ognuno
// scorre le proprie celle vicine), quindi gli accessi float4 in shared memory hanno
// indirizzi irregolari; il costo dei conflitti si misura con Nsight Compute (Step 4).
// ---------------------------------------------------------------------------------------

// forza sulla particella index dovuta alle particelle [start, end) di una cella;
// P contiene le posizioni a partire dall'indice globale base, oldVel e' in global memory
__device__ float3 collideRange(uint                       start,
                               uint                       end,
                               uint                       index,
                               float3                     pos,
                               float3                     vel,
                               const float4              *P,
                               uint                       base,
                               const float4 *__restrict__ oldVel)
{
    float3 force       = make_float3(0.0f);
    float  collideDist = cudaParams.particleRadius + cudaParams.particleRadius;

    for (uint j = start; j < end; j++) {
        if (j != index) {
            float3 pos2 = make_float3(P[j - base]);

            if (length(pos2 - pos) < collideDist) {
                float3 vel2 = make_float3(oldVel[j]);

                force += collideSpheres(
                    pos, pos2, vel, vel2, cudaParams.particleRadius, cudaParams.particleRadius, cudaParams.attraction);
            }
        }
    }

    return force;
}

__global__ void collideSmemD(float4 *__restrict__       newVel,
                             const float4 *__restrict__ oldPos,
                             const float4 *__restrict__ oldVel,
                             const uint *__restrict__   gridParticleHash,
                             const uint *__restrict__   gridParticleIndex,
                             const uint *__restrict__   cellStart,
                             const uint *__restrict__   cellEnd,
                             uint                       numParticles,
                             uint                       capacity)
{
    cg::thread_block cta = cg::this_thread_block();

    extern __shared__ float4 sPos[]; // capacity posizioni

    // striscia s = (dz + 1) * 3 + (dy + 1)
    __shared__ uint sFirst[9];  // prima particella della striscia
    __shared__ uint sLast[9];   // ... e particella successiva all'ultima
    __shared__ uint sOffset[9]; // posizione della striscia in sPos
    __shared__ bool sCached;    // le 9 strisce stanno nella shared memory?

    uint blockFirst = __mul24(blockIdx.x, blockDim.x);
    uint blockLast  = min(blockFirst + blockDim.x, numParticles); // esclusivo
    uint index      = blockFirst + threadIdx.x;

    // 1. estremi delle strisce: thread 2s e 2s+1 cercano inizio e fine della striscia s
    //    (18 thread dello stesso warp; blockDim.x >= 32)
    if (threadIdx.x < 18) {
        int  s     = threadIdx.x >> 1;
        bool upper = threadIdx.x & 1;
        int  gx    = cudaParams.gridSize.x;
        int  off   = (s / 3 - 1) * gx * (int)cudaParams.gridSize.y + (s % 3 - 1) * gx;
        int  key   = upper ? (int)gridParticleHash[blockLast - 1] + off + 2 : (int)gridParticleHash[blockFirst] + off - 1;
        key        = max(0, min(key, (int)cudaParams.numCells));

        // lower bound: prima particella con hash >= key
        uint lo = 0, hi = numParticles;

        while (lo < hi) {
            uint mid = (lo + hi) >> 1;

            if (gridParticleHash[mid] < (uint)key)
                lo = mid + 1;
            else
                hi = mid;
        }

        if (upper)
            sLast[s] = lo;
        else
            sFirst[s] = lo;
    }

    cg::sync(cta);

    // 2. offset delle strisce e controllo di capacita'
    if (threadIdx.x == 0) {
        uint total = 0;

        for (int s = 0; s < 9; s++) {
            sOffset[s] = total;
            total += sLast[s] - sFirst[s];
        }

        sCached = total <= capacity;
    }

    cg::sync(cta);

    // 3. copia cooperativa e coalescente delle strisce
    if (sCached) {
        for (int s = 0; s < 9; s++) {
            uint n = sLast[s] - sFirst[s];

            for (uint i = threadIdx.x; i < n; i += blockDim.x) {
                sPos[sOffset[s] + i] = oldPos[sFirst[s] + i];
            }
        }
    }

    cg::sync(cta);

    // 4. forze sulla particella del thread, nello stesso ordine di collideD
    if (index >= numParticles)
        return;

    float3 pos = make_float3(oldPos[index]);
    float3 vel = make_float3(oldVel[index]);

    int3   gridPos = calcGridPos(pos);
    float3 force   = make_float3(0.0f);

    for (int z = -1; z <= 1; z++) {
        for (int y = -1; y <= 1; y++) {
            int k = (z + 1) * 3 + (y + 1); // striscia che contiene le celle (x-1..x+1, y, z)

            for (int x = -1; x <= 1; x++) {
                uint   gridHash   = calcGridHash(gridPos + make_int3(x, y, z));
                uint   startIndex = cellStart[gridHash];
                float3 cellForce  = make_float3(0.0f);

                if (startIndex != 0xffffffff) {
                    uint endIndex = cellEnd[gridHash];

                    if (sCached && startIndex >= sFirst[k] && endIndex <= sLast[k]) {
                        cellForce =
                            collideRange(startIndex, endIndex, index, pos, vel, sPos, sFirst[k] - sOffset[k], oldVel);
                    }
                    else {
                        cellForce = collideRange(startIndex, endIndex, index, pos, vel, oldPos, 0, oldVel);
                    }
                }

                force += cellForce;
            }
        }
    }

    force += collideSpheres(pos,
                            cudaParams.colliderPos,
                            vel,
                            make_float3(0.0f, 0.0f, 0.0f),
                            cudaParams.particleRadius,
                            cudaParams.colliderRadius,
                            0.0f);

    uint originalIndex    = gridParticleIndex[index];
    newVel[originalIndex] = make_float4(vel + force, 0.0f);
}

#endif
