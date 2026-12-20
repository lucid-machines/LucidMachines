FROM python:3.12-slim
ARG RUNTIME=cpu
LABEL org.opencontainers.image.source="https://github.com/lucid-machines/LucidMachines"
RUN python -m pip install --no-cache-dir "torch>=2.6.0" --index-url https://download.pytorch.org/whl/${RUNTIME}
COPY lucid_machines-*-py3-none-any.whl /tmp/
RUN python -m pip install --no-cache-dir /tmp/*.whl && python -m pip check && useradd --create-home kcx
USER kcx
WORKDIR /home/kcx
ENTRYPOINT ["kcx"]
CMD ["--help"]
