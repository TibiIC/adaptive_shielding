#!/bin/bash
# Build bin/spectra-executor.jar from Tibi's spectra-executor fork: recompile the classes changed by the executor fix
# (JavaBDD finalizer race, ControllerExecutor leaks) against the previous jar and replace them in a copy of it.
#   ch8/build_executor.sh <out jar>
set -e
source "$(dirname "$0")/env.sh" >/dev/null 2>&1
S=$HOME/Documents/PhD/spectra-executor/tau.smlab.syntech.executor/src
L=$HOME/Documents/PhD/spectra-executor/lib
BASE=${BASE_JAR:-bin/spectra-executor.jar}
B=$(mktemp -d)
mkdir -p $B/classes
$JAVA_HOME/bin/javac --release 23 -nowarn -encoding UTF-8 -cp $BASE:$L/org.apache.commons.lang3-3.4.0.jar -d $B/classes \
  $S/net/sf/javabdd/BDDFactoryIntImpl.java $S/net/sf/javabdd/JTLVJavaFactory.java \
  $S/tau/smlab/syntech/controller/StaticController.java $S/tau/smlab/syntech/controller/executor/ControllerExecutor.java
cp $BASE "$1"
(cd $B/classes && $JAVA_HOME/bin/jar uf "$1" $(find . -name "*.class" | sed 's|^\./||'))
echo "built $1 ($(find $B/classes -name '*.class' | wc -l) classes replaced)"
