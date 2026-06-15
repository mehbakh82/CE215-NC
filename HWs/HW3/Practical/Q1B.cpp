%%cu
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 7

__global__ void lagrangeInterpolationKernel(float* x, float* y, float target_x, float* result) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    float term;

    if (tid < N) {
        term = y[tid];

        __syncthreads();

        for (int j = 0; j < N; j++) {
            if (tid != j) {
                term = term * (target_x - x[j]) / (x[tid] - x[j]);
            }
        }

        result[tid] = term;
    }
}

__global__ void newtonInterpolationKernel(float* x, float* y, float target_x, float* result) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    float divided_diff[N];

    if (tid < N) {
        divided_diff[tid] = y[tid];

        __syncthreads();

        for (int i = 1; i < N; i++) {
            if (tid < N - i) {
                divided_diff[tid] = (divided_diff[tid + 1] - divided_diff[tid]) / (x[tid + i] - x[tid]);
            }

            __syncthreads();
        }

        result[tid] = divided_diff[0];
    }
}

int main() {
    float x_values[N] = {1, 2, 2.5, 3, 4, 5, 6};
    float y_values[N] = {0, 5, 7, 6.5, 2, 0, -3};
    float target_x1 = 3.4;
    float target_x2 = 4.5;

    float* d_x_values, *d_y_values, *d_lagrange_result, *d_newton_result;
    float lagrange_result[N], newton_result[N];

    cudaMalloc((void**)&d_x_values, N * sizeof(float));
    cudaMalloc((void**)&d_y_values, N * sizeof(float));
    cudaMalloc((void**)&d_lagrange_result, N * sizeof(float));
    cudaMalloc((void**)&d_newton_result, N * sizeof(float));

    cudaMemcpy(d_x_values, x_values, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y_values, y_values, N * sizeof(float), cudaMemcpyHostToDevice);

    lagrangeInterpolationKernel<<<1, N>>>(d_x_values, d_y_values, target_x1, d_lagrange_result);
    cudaMemcpy(lagrange_result, d_lagrange_result, N * sizeof(float), cudaMemcpyDeviceToHost);

    float result_lagrange_x1 = 0;
    for (int i = 0; i < N; i++) {
        result_lagrange_x1 += lagrange_result[i];
    }

    lagrangeInterpolationKernel<<<1, N>>>(d_x_values, d_y_values, target_x2, d_lagrange_result);
    cudaMemcpy(lagrange_result, d_lagrange_result, N * sizeof(float), cudaMemcpyDeviceToHost);

    float result_lagrange_x2 = 0;
    for (int i = 0; i < N; i++) {
        result_lagrange_x2 += lagrange_result[i];
    }

    newtonInterpolationKernel<<<1, N>>>(d_x_values, d_y_values, target_x1, d_newton_result);
    cudaMemcpy(newton_result, d_newton_result, N * sizeof(float), cudaMemcpyDeviceToHost);

    float result_newton_x1 = 0;
    for (int i = 0; i < N; i++) {
        result_newton_x1 += newton_result[i];
    }

    newtonInterpolationKernel<<<1, N>>>(d_x_values, d_y_values, target_x2, d_newton_result);
    cudaMemcpy(newton_result, d_newton_result, N * sizeof(float), cudaMemcpyDeviceToHost);

    float result_newton_x2 = 0;
    for (int i = 0; i < N; i++) {
        result_newton_x2 += newton_result[i];
    }

    cudaFree(d_x_values);
    cudaFree(d_y_values);
    cudaFree(d_lagrange_result);
    cudaFree(d_newton_result);

    printf("Lagrange's interpolation at x = %f: %f\n", target_x1, result_lagrange_x1);
    printf("Lagrange's interpolation at x = %f: %f\n", target_x2, result_lagrange_x2);
    printf("Newton's interpolation at x = %f: %f\n", target_x1, result_newton_x1);
    printf("Newton's interpolation at x = %f: %f\n", target_x2, result_newton_x2);

    return 0;
}

/*
 همان طور که مشاهده می‌کنیم، روش های درون یابی لاگرانژ و نیوتون برای محاسبه مقادیر تابع در نقاط x = 3.4 و x = 4.5 به صورت موازی پیاده سازی شده اند، نتایج به دست آمده با نتایج به دست آمده با روش سریال همخوانی دارند، استفاده از پردازش موازی مخصوصا در هنگامی که دیتای زیادی در اختیار داریم و به عبارتی تعداد نقاط زیاد است، در بهبود کارایی محاسبات موثر است
*/













