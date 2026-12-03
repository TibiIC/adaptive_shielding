source ~/miniforge3/etc/profile.d/conda.sh
conda activate adaptive-gr1
R=$HOME/Documents/PhD/adaptive_shielding
export JAVA_HOME=/opt/homebrew/Cellar/openjdk/25/libexec/openjdk.jdk/Contents/Home
export PATH=$JAVA_HOME/bin:$PATH
export GR1_PROJECT_PATH=$R
export GR1_JVM_PATH=$JAVA_HOME/lib/server/libjvm.dylib
export GR1_SPECTRA_CLI=$R/bin/spectra-cli.jar
export GR1_SPECTRA_TOOLBOX=$R/bin/spectra_toolbox.jar
export GR1_SPECTRA_EXECUTOR=$R/bin/spectra-executor.jar
export PYTHONPATH=$R
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $R
export CH8_JVM_ARGS="${CH8_JVM_ARGS---finalization=disabled}"  # JavaBDD finalizer race, see README "Shield fault"
