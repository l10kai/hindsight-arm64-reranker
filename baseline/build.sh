#!/bin/sh
set -eu
cd "$(dirname "$0")"

# Never patch an operator's checkout or send unrelated files as build context.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp Containerfile gate.c rope.c attn.c rope.py "$work"
base=$(awk '/^FROM / {print $2}' Containerfile)
podman run --rm --pull=never --network=none --entrypoint cat "$base" \
    /app/api/hindsight_api/engine/cross_encoder.py > "$work/cross_encoder.py"
printf '%s  %s\n' 674a829d4a97eb0d6102eac6f80d560250897bedd47b032ba031a238ea0ff3c7 "$work/cross_encoder.py" | sha256sum -c -
tag=localhost/hindsight-api:1.3.2-a1-opt228
if [ "$#" -eq 0 ]; then
  tag=${A1_BUILD_IMAGE:-$tag}
  patch --batch --fuzz=0 -p1 -d "$work" < changes.patch
else
  # On a minimal N1 host without patch(1), accept the controller's patched
  # file only after checking both the upstream and final bytes.
  [ "$#" -eq 1 ] && printf '%s\n' "$1" | grep -Eq '^a1probe-[0-9a-f]{16}$' || exit 2
  cp cross_encoder.py "$work/cross_encoder.py"
  tag="$tag-$1"
fi
if podman image exists "$tag"; then
  echo "Refusing to replace $tag" >&2
  exit 2
else
  [ "$?" -eq 1 ] || exit 2
fi
cd "$work"
echo 'e7a25fd5259df2c16e4587114fe1af34b1afa9bea03c554125b34c8556878d6b  cross_encoder.py' | sha256sum -c -
compile() {
  gcc -O3 -mcpu=neoverse-n1 -fPIC -shared -ffp-contract=off -fopenmp -Wl,-z,defs -Wl,-z,now "$@" -lm
}
compile gate.c -o gate.so
compile rope.c attn.c -o rope_native.so
podman build --no-cache --pull=never --network=none -q -t "$tag" .
