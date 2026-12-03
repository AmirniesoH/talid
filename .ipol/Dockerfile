# use one of the images from this repository: https://github.com/centreborelli/ipol-docker-images/
FROM registry.ipol.im/ipol:v2-py3.11-pytorch

# install additional debian packages
COPY .ipol/packages.txt packages.txt
RUN apt-get update && apt-get install -y $(cat packages.txt) && rm -rf /var/lib/apt/lists/* && rm packages.txt

# install PyTorch (kept out of requirements.txt)
RUN pip3 install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch==2.1.0+cpu torchvision==0.16.0+cpu "numpy<2.0.0"

# copy the requirements.txt and install python packages
COPY requirements.txt requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt && rm requirements.txt

COPY ./mmdetection mmdetection 
RUN  pip3 install -e /mmdetection

# copy the code to $bin
ENV bin=/workdir/bin/
RUN mkdir -p $bin
WORKDIR $bin
COPY . .

RUN mkdir -p $bin/models

RUN wget -O ${bin}/models/TextDetector.pth "https://www.dropbox.com/scl/fi/5o5f64gs9ofa3tzcp3krf/TextDetector.pth?rlkey=kuqhfqf5s4ubismt4fqs2dqax&st=6suq6o4d&dl=1"
RUN wget -O ${bin}/models/LineDetector.pth "https://www.dropbox.com/scl/fi/zokwpfc88dshr69fj95oq/LineDetector.pth?rlkey=7qvh3lit71o0pfx1d242gpfsw&st=0uh7ut7x&dl=1"

# the execution will happen in the folder /workdir/exec
# it will be created by IPOL

# some QoL tweaks
ENV PYTHONDONTWRITEBYTECODE=1
ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
ENV PATH=$bin:$PATH



# $HOME is writable by the user `ipol`, but 
ENV HOME=/home/ipol
# chmod 777 so that any user can use the HOME, in case the docker is run with -u 1001:1001
RUN groupadd -g 1000 ipol && useradd -m -u 1000 -g 1000 ipol -d $HOME && chmod -R 777 $HOME
USER ipol
