#!/bin/bash
# ch8/synth.sh <name> <spec file> : static controller into results/ch8_overnight/controllers/minepump/<name>
source "$(dirname "$0")/env.sh"
O=results/ch8_overnight/controllers/minepump/$1
mkdir -p $O && cp "$2" $O/spec.spectra
java -jar bin/spectra-cli.jar -i $O/spec.spectra --jtlv -s --static -o $O 2>&1 | grep -v WARNING
