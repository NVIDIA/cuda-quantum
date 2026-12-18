# CUDA-Q Realtime Runtime Dependencies

<!-- include: nvjitlink -->
GPU dispatch also loads `nvJitLink`. A CUDA toolkit installation includes it.
Where only the CUDA runtime is installed, add it from the CUDA repository, for
example:

```bash
sudo apt-get install -y libnvjitlink-13-0   # Ubuntu, CUDA 13.0
sudo apt-get install -y libnvjitlink-12-6   # Ubuntu, CUDA 12.6
sudo dnf install -y libnvjitlink-13-0       # RHEL, CUDA 13.0
sudo dnf install -y libnvjitlink-12-6       # RHEL, CUDA 12.6
```

<!-- include: doca -->
The RoCE bridges need one package from the
[`DOCA`](https://developer.nvidia.com/doca-downloads) repository,
`doca-sdk-gpunetio`. It provides `GPUNetIO` for GPU RoCE and pulls in
`libibverbs` for CPU RoCE. Its version must match the `DOCA` version CUDA-Q
Realtime was built with, 3.4.0.

The daqiri bridge also loads `librdmacm` and `libnuma`, which the same
commands install. Take `librdmacm` from the `DOCA` repository, so that it
matches the `libibverbs` that `doca-sdk-gpunetio` brings.

If the `DOCA` 3.4.0 repository is already set up on the machine, for example
by a `DOCA`-Host installation for its NIC, install the packages directly with
`apt-get install doca-sdk-gpunetio librdmacm1 libnuma1` or
`dnf install doca-sdk-gpunetio librdmacm numactl-libs`. Otherwise, use the
commands below for your distribution.

On Ubuntu (needs `curl`):

<!-- runtime-dependencies: apt -->
```bash
DOCA_VERSION=3.4.0
DOCA_REPO=https://linux.mellanox.com/public/repo/doca
DISTRO=ubuntu$(. /etc/os-release && echo "$VERSION_ID")
ARCH=$(uname -m | sed 's/aarch64/arm64-sbsa/')
sudo mkdir -p /etc/apt/keyrings
curl -fsSL "$DOCA_REPO/public_keys/nvidia-doca-rpm-gpg-public-key.asc" |
  sudo tee /etc/apt/keyrings/doca.asc > /dev/null
echo "deb [signed-by=/etc/apt/keyrings/doca.asc] $DOCA_REPO/$DOCA_VERSION/$DISTRO/$ARCH/ ./" |
  sudo tee /etc/apt/sources.list.d/doca.list
sudo apt-get update
sudo apt-get install -y doca-sdk-gpunetio librdmacm1 libnuma1
```

On RHEL and compatible distributions:

<!-- runtime-dependencies: dnf -->
```bash
DOCA_VERSION=3.4.0
DOCA_REPO=https://linux.mellanox.com/public/repo/doca
DISTRO=rhel$(. /etc/os-release && echo "${VERSION_ID%%.*}")
ARCH=$(uname -m | sed 's/aarch64/arm64-sbsa/')
sudo tee /etc/yum.repos.d/doca.repo > /dev/null << EOF
[doca]
name=NVIDIA DOCA $DOCA_VERSION
baseurl=$DOCA_REPO/$DOCA_VERSION/$DISTRO/$ARCH/
enabled=1
gpgcheck=1
gpgkey=$DOCA_REPO/public_keys/nvidia-doca-rpm-gpg-public-key.asc
EOF
sudo dnf install -y doca-sdk-gpunetio librdmacm numactl-libs
```

The GPU RoCE and daqiri bridges and the `HSB` playback tools also load the
CUDA driver library, `libcuda.so.1`, which the NVIDIA driver installs. In a
container, it is available when the container is started with `--gpus`.
