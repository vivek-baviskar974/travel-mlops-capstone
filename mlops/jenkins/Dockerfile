FROM jenkins/jenkins:lts-jdk21

# need root to install packages
USER root

# docker cli so jenkins can build images through the mounted docker socket
RUN apt-get update && apt-get install -y docker.io git && rm -rf /var/lib/apt/lists/*