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

RUN wget -O ${bin}/checkpoints/LDLD_LayoutDetection_Model.pth "https://www.dropbox.com/scl/fi/w6gtvzubj9io2gt31xmhg/LDLD_LayoutDetection_Model.pth?rlkey=2i2rmn020a2fqiba20tspmqfc&st=ctca8lk9&dl=1"
RUN wget -O ${bin}/checkpoints/LDLD_LineDetection_Model.pt "https://www.dropbox.com/scl/fi/r5fc4epkazb8ttbwjpqb7/LDLD_LineDetection_Model.pt?rlkey=toct8vx8ah5xf6mk6zushn9cl&st=wjyf1s4c&dl=1"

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
