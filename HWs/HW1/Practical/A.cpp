#include <iostream>
#include <chrono>

const int matrixSize = 1024;

void multiplyMatrices(float **a, float **b, float **result) {
    for (int i = 0; i < matrixSize; ++i) {
        for (int j = 0; j < matrixSize; ++j) {
            result[i][j] = 0.0;
            for (int k = 0; k < matrixSize; ++k) {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }
}

int main() {
    float **matrixA = new float*[matrixSize];
    float **matrixB = new float*[matrixSize];
    float **resultMatrix = new float*[matrixSize];

    for (int i = 0; i < matrixSize; ++i) {
        matrixA[i] = new float[matrixSize];
        matrixB[i] = new float[matrixSize];
        resultMatrix[i] = new float[matrixSize];
    }

    for (int i = 0; i < matrixSize; ++i) {
        for (int j = 0; j < matrixSize; ++j) {
            matrixA[i][j] = 1.0;
            matrixB[i][j] = 2.0;
        }
    }

    auto start = std::chrono::high_resolution_clock::now();

    multiplyMatrices(matrixA, matrixB, resultMatrix);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    std::cout << "Time taken for matrix multiplication: " << duration.count() << " milliseconds" << std::endl;

    for (int i = 0; i < matrixSize; ++i) {
        delete[] matrixA[i];
        delete[] matrixB[i];
        delete[] resultMatrix[i];
    }

    delete[] matrixA;
    delete[] matrixB;
    delete[] resultMatrix;

    return 0;
}
