# SPDX-License-Identifier: MPL-2.0
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04
COPY probe.cpp /tmp/probe.cpp
RUN set -eu; cd /tmp; \
    g++ -I/usr/local/cuda/include -L/usr/local/cuda/lib64 probe.cpp -DBASE -L/usr/local/cuda/lib64/stubs -lcuda -o /base; \
    g++ -I/usr/local/cuda/include -L/usr/local/cuda/lib64 probe.cpp -L/usr/local/cuda/lib64/stubs -lcuda -lcublas -o /linked; \
    g++ -I/usr/local/cuda/include -L/usr/local/cuda/lib64 probe.cpp -DDYNAMIC -L/usr/local/cuda/lib64/stubs -lcuda -ldl -o /dynamic
COPY dnn.cpp /tmp/dnn.cpp
RUN g++ -I/usr/local/cuda/include /tmp/dnn.cpp -L/usr/local/cuda/lib64/stubs -lcuda -ldl -o /dnn-test
