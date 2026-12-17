#!/bin/sh
# Certificate chains for the testbed. One CA + one leaf per family.
# Normal families: CA and leaf use the same algorithm (homogeneous chain).
# hybridpki: ML-DSA-65 leaf signed by a classical RSA-2048 CA (the agreed "hybrid PKI" definition).
set -e
OSSL=/opt/ossl35/bin/openssl
export LD_LIBRARY_PATH=/opt/ossl35/lib
OUT=${1:-${TB_DIR:-$HOME/tb}/certs}
mkdir -p "$OUT"; cd "$OUT"

genkey() { # name alg
  case "$2" in
    rsa2048) $OSSL genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "$1.key" ;;
    rsa3072) $OSSL genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:3072 -out "$1.key" ;;
    p256)    $OSSL genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-256 -out "$1.key" ;;
    p384)    $OSSL genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-384 -out "$1.key" ;;
    mldsa65) $OSSL genpkey -algorithm ML-DSA-65 -out "$1.key" ;;
    mldsa87) $OSSL genpkey -algorithm ML-DSA-87 -out "$1.key" ;;
  esac
}
md() { case "$1" in rsa*|p256) echo "-sha256";; p384) echo "-sha384";; *) echo "";; esac; }

mkfam() { # family ca_alg leaf_alg
  F=$1; CA=$2; LF=$3
  genkey "$F.ca" "$CA"
  $OSSL req -x509 -new -key "$F.ca.key" $(md "$CA") -days 3650 -subj "/CN=Testbed CA $F" \
      -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign" -out "$F.ca.pem"
  genkey "$F.leaf" "$LF"
  $OSSL req -new -key "$F.leaf.key" -subj "/CN=server.testbed" -out "$F.leaf.csr"
  printf "basicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\nsubjectAltName=DNS:server.testbed\n" > ext.cnf
  $OSSL x509 -req -in "$F.leaf.csr" -CA "$F.ca.pem" -CAkey "$F.ca.key" -CAcreateserial $(md "$CA") -days 825 \
      -extfile ext.cnf -out "$F.leaf.pem"
  cat "$F.leaf.pem" "$F.ca.pem" > "$F.chain.pem"   # server sends leaf + CA (as many deployments do)
  $OSSL verify -CAfile "$F.ca.pem" "$F.leaf.pem"
}

mkfam rsa      rsa2048 rsa2048
mkfam rsa3072  rsa3072 rsa3072
mkfam ecdsa_p256 p256  p256
mkfam ecdsa_p384 p384  p384
mkfam mldsa65  mldsa65 mldsa65
mkfam mldsa87  mldsa87 mldsa87
mkfam hybridpki rsa2048 mldsa65
rm -f ext.cnf *.csr *.srl
ls -l *.chain.pem
