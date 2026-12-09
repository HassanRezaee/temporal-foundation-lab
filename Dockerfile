FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir .
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
ENTRYPOINT ["temporal-lab"]
