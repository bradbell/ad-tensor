#! /usr/bin/env bash
set -e -u
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
# SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
# SPDX-FileContributor: 2026 Bradley M. Bell
# -----------------------------------------------------------------------------
# echo_eval
echo_eval() {
   echo $*
   eval $*
}
#
# script_path
script_dir="$( dirname -- "${BASH_SOURCE[0]}" )"
script_dir="$( cd -- "$script_dir" &> /dev/null && pwd )"
script_path="$script_dir/$(basename $0)"
# -----------------------------------------------------------------------------
if [ ! -e "tools/run_cmake.sh" ]
then
   echo "tools/run_cmake.sh: must be executed from its parent directory"
   exit 1
fi
# -----------------------------------------------------------------------------
cmake_build_type='debug'
cmake_c_compiler='gcc'
cmake_cxx_compiler='g++'
include_gtest="true"
include_plugin='true'
build_dir='build/yes_plugin'
cmake_prefix_path=''
while [ "$#" -ge 1 ]
do
    case $1 in

        --help)
        echo 'usage: tools/run_cmake.sh [flag1 [flag2 .. ] ]'
        echo 'possible flags: --help --release --clang --no_gtest --no_plugin --conda'
        exit 0
        ;;

        --release)
        cmake_build_type='release'
        ;;

        --clang)
        cmake_c_compiler='clang'
        cmake_cxx_compiler='clang++'
        ;;

        --no_gtest)
        include_gtest='false'
        ;;

        --no_plugin)
        include_plugin='false'
        build_dir='build/no_plugin'
        ;;

        --conda)
        cmake_prefix_path="$CONDA_PREFIX"
        ;;

        *)
        echo 'usage: tools/run_cmake.sh [flag1 [flag2 .. ] ]'
        echo 'possible flags: --help --release --clang --conda'
        exit 1
        ;;

    esac
    shift
done
# -----------------------------------------------------------------------------
# toch_dir
torch_dir=$(tools/torch_dir.py)
#
# prefix
prefix="$(pwd)/build/prefix"
#
# $build_dir
if [ ! -e $build_dir ]
then
    mkdir $build_dir
fi
cd $build_dir
if [ -e CMakeCache.txt ]
then
    rm -r CMakeCache.txt
fi
# temp.sed
# kineto library is not needed for cpu only version; see
# https://github.com/pytorch/pytorch/issues/110259
cat << EOF > temp.sed
/^ *CMake Warning at .*TorchConfig.cmake/ b one
/^ *CMake Warning at .*torch-config.cmake/ b one
b end
: one
N
/\\n *library kineto not found./! b end
:loop
N
/\\n *\$/! b loop
d
#
: end
EOF
#
# cxx_flags
cxx_flags='-Wall -pedantic-errors -Wshadow -Wfloat-conversion -Wconversion'
#
# cmake
cat << EOF > temp.cmd
cmake -S ../.. -B . \\
    -G Ninja \\
    -D include_gtest=$include_gtest \\
    -D include_plugin=$include_plugin \\
    -D Torch_DIR=$torch_dir \\
    -D CMAKE_BUILD_TYPE=$cmake_build_type \\
    -D CMAKE_CXX_FLAGS='$cxx_flags' \\
    -D CMAKE_C_COMPILER=$cmake_c_compiler \\
    -D CMAKE_CXX_COMPILER=$cmake_cxx_compiler \\
    -D CMAKE_INSTALL_PREFIX=$prefix \\
    -D CMAKE_PREFIX_PATH=$cmake_prefix_path
EOF
cat temp.cmd
if ! source temp.cmd 2> cmake.err
then
    echo "run_cmake.sh: errors in cmake output see $build_dir/cmake.err"
    exit 1
else
    if sed -f temp.sed cmake.err | grep 'CMake Warning' > /dev/null
    then
        echo "run_cmake.sh: warnings in cmake output; see $build_dir/cmake.err"
        exit 1
    fi
fi
#
echo "$script_path: OK"
exit 0
