BOARDS += cuda

X86_DGPU_ARGS := ARCH=amd64

local-cuda: version
	$(X86_DGPU_ARGS) docker buildx bake --file=docker/cuda/cuda.hcl cuda \
		--set cuda.tags=frigate:latest-cuda \
		--load

build-cuda:
	$(X86_DGPU_ARGS) docker buildx bake --file=docker/cuda/cuda.hcl cuda \
		--set cuda.tags=$(IMAGE_REPO):${GITHUB_REF_NAME}-$(COMMIT_HASH)-cuda

push-cuda: build-cuda
	$(X86_DGPU_ARGS) docker buildx bake --file=docker/cuda/cuda.hcl cuda \
		--set cuda.tags=$(IMAGE_REPO):${GITHUB_REF_NAME}-$(COMMIT_HASH)-cuda \
		--push
