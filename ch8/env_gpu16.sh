# gpu16 counterpart of ch8/env.sh (Minepump GR(1) runs). Limits agreed with specrepair-87: <=3 threads, nice 10.
R=/vol/bitbucket/tg4018/ch8_minepump
export PATH=/vol/bitbucket/tg4018/ch8_seaquest/venv/bin:$PATH
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64
export GR1_PROJECT_PATH=$R GR1_JVM_PATH=$JAVA_HOME/lib/server/libjvm.so
export GR1_SPECTRA_CLI=$R/bin/spectra-cli.jar GR1_SPECTRA_EXECUTOR=$R/bin/spectra-executor.jar
export PYTHONPATH=$R OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CH8_JVM_ARGS="${CH8_JVM_ARGS---finalization=disabled}"
cd $R
