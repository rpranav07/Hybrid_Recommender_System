#!/bin/bash
# Pull and (re)start the container. IMAGE_URI / AWS_REGION come from image.env, which the
# deploy workflow generates - no account IDs or registry names are hardcoded in the repo.
set -euo pipefail
exec > >(tee -a /home/ubuntu/start_docker.log) 2>&1

source "$(dirname "$0")/image.env"
REGISTRY="${IMAGE_URI%%/*}"

echo "Logging in to ${REGISTRY}..."
aws ecr get-login-password --region "${AWS_REGION}" | docker login --username AWS --password-stdin "${REGISTRY}"

echo "Pulling ${IMAGE_URI}..."
docker pull "${IMAGE_URI}"

docker rm -f hybrid_recsys 2>/dev/null || true

echo "Starting container..."
docker run -d --name hybrid_recsys --restart unless-stopped -p 80:8000 "${IMAGE_URI}"
echo "Container started."
