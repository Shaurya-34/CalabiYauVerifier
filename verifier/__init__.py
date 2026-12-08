import os

# The matrices here are tiny. One BLAS thread per process and a capped worker
# count keep the process pools within the memory of a 16 GB machine.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
WORKERS = min(8, os.cpu_count() or 1)
