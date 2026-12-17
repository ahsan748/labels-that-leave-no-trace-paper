#!/bin/sh
# Two network namespaces joined by a veth pair, mirroring the CIC set-up
# (client 172.18.0.3 -> server 172.18.0.2). MTU 1500; offloads off so the capture sees wire-size segments.
set -e
ip netns del tbc 2>/dev/null || true
ip netns del tbs 2>/dev/null || true
ip netns add tbc; ip netns add tbs
ip link add vc type veth peer name vs
ip link set vc netns tbc; ip link set vs netns tbs
ip -n tbc addr add 172.18.0.3/24 dev vc; ip -n tbs addr add 172.18.0.2/24 dev vs
for ns in tbc tbs; do ip -n $ns link set lo up; done
ip -n tbc link set vc mtu 1500 up; ip -n tbs link set vs mtu 1500 up
ip netns exec tbc ethtool -K vc tso off gso off gro off tx off rx off >/dev/null 2>&1 || true
ip netns exec tbs ethtool -K vs tso off gso off gro off tx off rx off >/dev/null 2>&1 || true
ip netns exec tbc ping -c1 -W1 172.18.0.2 >/dev/null && echo NET_OK
