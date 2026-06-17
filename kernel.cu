/*-
 * Copyright (c) 2019 jarpex.ru
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * v0.4.2
 */

#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <curand_kernel.h>
#include <ctime>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <vector>
#include <string>

#define ver_major 0
#define ver_middle 6
#define ver_minor 56

__global__ void cudaRand(double *d_out)
{
	int i = blockDim.x * blockIdx.x + threadIdx.x;
	curandState state;
	curand_init((unsigned long long)clock() + i, 0, 0, &state);

	d_out[i] = curand_uniform_double(&state);
}

int main(int argc, char** argv)
{
	setlocale(LC_ALL, "ru_RU.UTF-8");

	int deviceCount;
	cudaDeviceProp deviceProp;

	if (argc == 1) {
		printf("Для работы приложения необходимо задать аргументы:\n\n");
		printf("-b число         -- количество SM-блоков\n");
		printf("-t число         -- количество потоков\n");
		printf("-h               -- справка по работе с приложением\n");
		printf("-v               -- версия приложения\n");
		printf("-i               -- конфигурация устройства\n\n");
		printf("Также доступны длинные опции:\n\n");
		printf("--blocks число   -- количество SM-блоков\n");
		printf("--threads число  -- количество потоков\n");
		printf("--help           -- справка по работе с приложением\n");
		printf("--version        -- версия приложения\n");
		printf("--info           -- конфигурация устройства\n\n");

		return 0;
	}
	else {
		using namespace std;

		vector<string> args(argv + 1, argv + argc);
		int blocks = 0;
		int N = 0;

		for (vector<string>::iterator i = args.begin(); i != args.end(); ++i) {
			if (*i == "-h" || *i == "--help") {
				cout << "Мануал по работе с приложением:" << endl;
				cout << "Приложение разработано для ускорения генерации квази-рандомизированных чисел." << endl;
				cout << "Для генерации чисел, приложение использует унифицированные шейдерные блоки." << endl;
				cout << "За генерацию отвечает библиотека cuRAND. Для получения числа необходимо зада-" << endl;
				cout << "ть, как минимум, два аргумента: количество SM-блоков для данной операции, а" << endl;
				cout << "также количество потоков. Стоит обратить внимание на то, что каждый GPU имеет" << endl;
				cout << "аппаратное ограничение каждого из двух вышеперечисленных аргументов, в связи" << endl;
				cout << "с чем, необходимо ознакомиться с технической документацией предоставленного" << endl;
				cout << "оборудования, перед началом работы с данным программным обеспечением." << endl << endl;
				printf("Список аргументов командной строки:\n\n");
				printf("-b число         -- количество SM-блоков\n");
				printf("-t число         -- количество потоков\n");
				printf("-h               -- справка по работе с приложением\n");
				printf("-v               -- версия приложения\n");
				printf("-i               -- конфигурация устройства\n\n");
				printf("Также доступны длинные опции:\n\n");
				printf("--blocks число   -- количество SM-блоков\n");
				printf("--threads число  -- количество потоков\n");
				printf("--help           -- справка по работе с приложением\n");
				printf("--version        -- версия приложения\n");
				printf("--info           -- конфигурация устройства\n\n");

				return 0;
			}
			else if (*i == "-v" || *i == "--version") {
				cout << "v" << ver_major << "." << ver_middle << "." << ver_minor << endl;

				return 0;
			}
			else if (*i == "-b" || *i == "--blocks") {
				if (i+1 != args.end()) {
					blocks = stoi(*++i);
				}
			}
			else if (*i == "-t" || *i == "--threads") {
				if (i + 1 != args.end()) {
					N = stoi(*++i);
				}
			}
			else if (*i == "-i" || *i == "--info") {
				cudaGetDeviceCount(&deviceCount);
				printf("Количество устройств CUDA: %d\n\n", deviceCount);
				for (int i = 0; i < deviceCount; i++)
				{
					cudaGetDeviceProperties(&deviceProp, i);
					int cores = 0;
					int mp = deviceProp.multiProcessorCount;
					switch (deviceProp.major) {
					case 2: // Fermi
						if (deviceProp.minor == 1) cores = mp * 48;
						else cores = mp * 32;
						break;
					case 3: // Kepler
						cores = mp * 192;
						break;
					case 5: // Maxwell
						cores = mp * 128;
						break;
					case 6: // Pascal
						if (deviceProp.minor == 1) cores = mp * 128;
						else if (deviceProp.minor == 0) cores = mp * 64;
						else printf("Неизвестное устройство\n");
						break;
					case 7: // Volta
						if (deviceProp.minor == 0) cores = mp * 64;
						else printf("Неизвестное устройство\n");
						break;
					default:
						printf("Неизвестное устройство\n");
						break;
					}
					printf("Название GPU: %s\n", deviceProp.name);
					printf("Количество ядер CUDA: %d\n", cores);
					printf("Максимальное количество потоков за вызов: %d\n", deviceProp.maxThreadsPerBlock);
				}
				return 0;
			}
		}
		if (blocks > 0 && N > 0) {
			double *h_v = new double[N];
			double *d_out;
			cudaMalloc((void**)&d_out, N * sizeof(double));
			cudaRand << < blocks, N >> > (d_out);
			cudaMemcpy(h_v, d_out, N * sizeof(double), cudaMemcpyDeviceToHost);
			for (size_t i = 0; i < N-1; i++)
				printf("%f\n", h_v[i]);
			printf("%f", h_v[N-1]);
			cudaFree(d_out);
			delete[] h_v;
			return 0;
		}
		else {
			cout << "Не указаны необходимые аргументы. Подробнее -h" << endl;
		}
		return 0;
	}
}