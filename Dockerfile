FROM nvcr.io/nvidia/pytorch:21.03-py3

ENV DEBIAN_FRONTEND=noninteractive
ENV LC_ALL=C.UTF-8
ENV LANG=C.UTF-8

SHELL [ "bash", "-c" ]

# Install system packages
RUN apt update && \
    apt install -yq \
        ffmpeg \
        dkms \
        build-essential \
        jq \
        jp \
        tree \
        screen \
        vim \
        git \
        wget \
        curl \
        unzip \
        htop \
        tldr \
        libfreetype6-dev \
        pkg-config \
        libpng-dev

# Install Miniconda
# RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh && \
#     bash ~/miniconda.sh -b -p /opt/conda && \
#     rm ~/miniconda.sh && \
#     /opt/conda/bin/conda clean -afy

# ENV PATH="/opt/conda/bin:$PATH"


# Install Python dependencies
COPY requirements_minimal.txt /workspace/requirements_minimal.txt
RUN pip install --upgrade pip && \
    pip install "setuptools<60.0" && \
    pip install numpy Cython && \
    pip install -r /workspace/requirements_minimal.txt

# Install torchlight in editable mode
COPY torchlight/ /workspace/torchlight/
RUN pip install -e /workspace/torchlight

WORKDIR /workspace

# docker run --gpus all -v $PWD:/workspace/ --name gap -it --shm-size=64g gap /bin/bash
