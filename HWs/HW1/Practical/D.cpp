%%cu
#include <iostream>

const int N = 10240;
const int TILE_SIZE = 32;

__global__ void matrixMultiplyTiled(float *A, float *B, float *C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float shared_A[TILE_SIZE][TILE_SIZE];
    __shared__ float shared_B[TILE_SIZE][TILE_SIZE];

    float sum = 0.0;

    for (int tile = 0; tile < n / TILE_SIZE; tile++) {
        int tile_row = threadIdx.y;
        int tile_col = threadIdx.x;

        shared_A[tile_row][tile_col] = A[row * n + tile * TILE_SIZE + tile_col];
        shared_B[tile_row][tile_col] = B[(tile * TILE_SIZE + tile_row) * n + col];

        __syncthreads();

        for (int i = 0; i < TILE_SIZE; i++) {
            sum += shared_A[tile_row][i] * shared_B[i][tile_col];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        C[row * n + col] = sum;
    }
}

int main() {
    float *h_A = new float[N * N];
    float *h_B = new float[N * N];
    float *h_C = new float[N * N];

    for (int i = 0; i < N * N; i++) {
        h_A[i] = 1.0;
        h_B[i] = 2.0;
    }

    float *d_A, *d_B, *d_C;
    cudaMalloc((void**)&d_A, N * N * sizeof(float));
    cudaMalloc((void**)&d_B, N * N * sizeof(float));
    cudaMalloc((void**)&d_C, N * N * sizeof(float));

    cudaMemcpy(d_A, h_A, N * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, N * N * sizeof(float), cudaMemcpyHostToDevice);

    dim3 dimGrid(N / TILE_SIZE, N / TILE_SIZE);
    dim3 dimBlock(TILE_SIZE, TILE_SIZE);

    matrixMultiplyTiled<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, N);

    cudaMemcpy(h_C, d_C, N * N * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    std::cout << "Matrix multiplication with tiling completed." << std::endl;

    return 0;
}
