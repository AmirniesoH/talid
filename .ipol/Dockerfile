# use one of the images from this repository: https://github.com/centreborelli/ipol-docker-images/
FROM registry.ipol.im/ipol:v2-py3.11-pytorch

# install additional debian packages
COPY .ipol/packages.txt packages.txt
RUN apt-get update && apt-get install -y $(cat packages.txt) && rm -rf /var/lib/apt/lists/* && rm packages.txt

# copy the requirements.txt and install python packages
COPY requirements.txt requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt && rm requirements.txt

COPY ./mmdetection mmdetection 
RUN  pip3 install -e /mmdetection

# copy the code to $bin
ENV bin /workdir/bin/
RUN mkdir -p $bin
WORKDIR $bin
COPY . .

RUN mkdir -p $bin/checkpoints

RUN wget -O ${bin}/checkpoints/TextDetection.pth "https://www.dropbox.com/scl/fi/dyv56qgikjh12gd5m0kxc/TextDetection.pth?rlkey=bphaqf6u9qmnvnnn52ypusf9m&st=vch79up5&dl=1"
RUN wget -O ${bin}/checkpoints/LineDetection.pt "https://www.dropbox.com/scl/fi/tdgpk2w64vzu7u1un0djk/LineDetection.pt?rlkey=31073jl6ftmq3en1030wiexzs&st=k9c0bn4r&dl=1"

# the execution will happen in the folder /workdir/exec
# it will be created by IPOL

# some QoL tweaks
ENV PYTHONDONTWRITEBYTECODE 1
ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION python
ENV PATH $bin:$PATH



# $HOME is writable by the user `ipol`, but 
ENV HOME /home/ipol
# chmod 777 so that any user can use the HOME, in case the docker is run with -u 1001:1001
RUN groupadd -g 1000 ipol && useradd -m -u 1000 -g 1000 ipol -d $HOME && chmod -R 777 $HOME
USER ipol
