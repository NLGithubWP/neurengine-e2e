# NeurEngine end-to-end evaluation image (thesis Chapter 6).
# Contents: the NeurDB engine with NeurQO, NeurMO and NeurRT (compiled), the AI engine server,
# the NeurQO policy server with its checkpoint, the TabPFN checkpoint, and the three databases
# (avito, rel_event, rel_hm). The experiment scripts are not in the image: mount the
# neurengine-e2e repository at /workspace.
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv locales ca-certificates procps \
        libev4 libicu70 libssl3 libuv1 libwebsockets16 libgomp1 \
    && locale-gen en_US.UTF-8 && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 -s /bin/bash neurdb
ENV NEURDBPATH=/code/neurdb-dev PGDATA=/code/neurdb-dev/build/data \
    PATH=/code/neurdb-dev/build/psql/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
COPY --chown=1000:1000 venv /code/neurdb-dev/.venv
COPY --chown=1000:1000 venv-data /code/neurdb-dev/.venv-data
COPY --chown=1000:1000 psql /code/neurdb-dev/build/psql
COPY --chown=1000:1000 aiengine-runtime /code/neurdb-dev/aiengine/runtime
COPY --chown=1000:1000 neurqo_runtime /code/neurdb-dev/build/neurqo_runtime
COPY --chown=1000:1000 tabpfn-cache /home/neurdb/.cache/tabpfn
COPY --chown=1000:1000 data /code/neurdb-dev/build/data
# The NeurDB Python API (an editable install of .venv points here) and PyYAML, which the
# original image provided as a system package of the Ubuntu base.
COPY --chown=1000:1000 api-python /code/neurdb-dev/build/api/python
COPY docker/neurengine-start.sh docker/nqo-server.sh /usr/local/bin/
RUN apt-get update && apt-get install -y --no-install-recommends python3-yaml \
    && rm -rf /var/lib/apt/lists/* \
    && chmod 755 /usr/local/bin/neurengine-start.sh /usr/local/bin/nqo-server.sh \
    && chmod 700 /code/neurdb-dev/build/data && chown 1000:1000 /code/neurdb-dev /code/neurdb-dev/build \
    && mkdir -p /workspace && chown 1000:1000 /workspace
USER neurdb
WORKDIR /workspace
EXPOSE 5432
CMD ["/usr/local/bin/neurengine-start.sh"]
