%%cu
#include <iostream>

int N = 1024;
const int BLOCK_SIZE = 16;

__global__ void matrixMultiplyShared(float *A, float *B, float *C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float shared_A[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float shared_B[BLOCK_SIZE][BLOCK_SIZE];

    float sum = 0.0;

    for (int i = 0; i < n / BLOCK_SIZE; i++) {
        shared_A[threadIdx.y][threadIdx.x] = A[row * n + i * BLOCK_SIZE + threadIdx.x];
        shared_B[threadIdx.y][threadIdx.x] = B[(i * BLOCK_SIZE + threadIdx.y) * n + col];

        __syncthreads();

        for (int j = 0; j < BLOCK_SIZE; j++) {
            sum += shared_A[threadIdx.y][j] * shared_B[j][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        C[row * n + col] = sum;
    }
}

int main() {
    while (true) {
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

        dim3 dimGrid(N / BLOCK_SIZE, N / BLOCK_SIZE);
        dim3 dimBlock(BLOCK_SIZE, BLOCK_SIZE);

        matrixMultiplyShared<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, N);

        cudaMemcpy(h_C, d_C, N * N * sizeof(float), cudaMemcpyDeviceToHost);

        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);

        delete[] h_A;
        delete[] h_B;
        delete[] h_C;

        std::cout << "Matrix multiplication with dimension " << N << " completed." << std::endl;

        N *= 2;
    }

    return 0;
}
