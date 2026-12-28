CFLAGS += -std=gnu11 -O2 -Wall -Wextra -Werror -DDOCA_ALLOW_EXPERIMENTAL_API
CUDA_HOME ?= /usr/local/cuda

.PHONY: collector probe test
collector: build/collector
probe: build/probe

build:
	mkdir -p $@

build/collector: src/collector.c | build
	$(CC) $(CFLAGS) $< -o $@ $(shell pkg-config --cflags --libs doca-telemetry doca-common)

build/probe: src/probe.c | build
	$(CC) $(CFLAGS) -I$(CUDA_HOME)/include $< -o $@ -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -lcuda -libverbs

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -v
