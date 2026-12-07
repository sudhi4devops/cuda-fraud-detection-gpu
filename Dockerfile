# syntax=docker/dockerfile:1.7
# ---- build the CUDA and CPU libraries ----
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY native ./native
RUN mkdir -p build \
 && nvcc -O3 --use_fast_math -std=c++17 -shared -Xcompiler -fPIC,-Wall -Inative/include \
      -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
      -gencode arch=compute_86,code=sm_86 -gencode arch=compute_90,code=sm_90 \
      native/src/fraud_gpu.cu -o build/libfraud_gpu.so \
 && g++ -O3 -std=c++17 -shared -fPIC -Wall -Wextra -Werror -Inative/include \
      native/src/fraud_cpu.cpp -o build/libfraud_cpu.so

# ---- runtime: CUDA runtime base, Python service, non-root ----
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 FRAUD_LIB_DIR=/srv/build
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
WORKDIR /srv
COPY --from=build /src/build ./build
COPY service ./service
USER 10001
EXPOSE 8000
CMD ["uvicorn", "service.api:app", "--host", "0.0.0.0", "--port", "8000"]
