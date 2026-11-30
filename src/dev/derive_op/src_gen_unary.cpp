// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
{xrst_begin src_gen_unary dev}
{xrst_spell
    op
    newline
}

Generate Source Code for Unary Operators
########################################

Syntax
******
{xrst_code cpp}
    src = src_gen_unary(op_index, agraph, variable_agraph, tensor_src);
{xrst_code}

Prototype
*********
{xrst_literal ,
    BEGIN_SRC_GEN_BINARY, END_SRC_GEN_BINARY
}

op_index
********
is the index of this operator in the operation sequence.
It is also the index of the result for this operator.
It must be greater than zero, because the first result is an
independent parameter tensor.

op_vitype
*********
is the type of the operator sequence; i.e., parameter or variable.

agraph
******
Is the :ref:`agraph-name` for the operation sequence that we are using.


tensor_src
**********
The function call
{xrst_code cpp}
    src = tensor_src(index, vitype)
{xrst_code}
returns a source code representation of a
constant, parameter of variable (depending on vitype) with the specified index.
The return, src, can be used to set or get the corresponding value.
There are no newline characters in src; hence it is one line of source code.

src
===
Is the source code corresponding to the unary operator at index op_index.

{xrst_end src_gen_unary}
*/
#include <cassert>
#include <format>
#include <string>
#include <functional>
#include <iostream>
#include <ad_tensor/dev/vitype.hpp>
#include <ad_tensor/dev/agraph.hpp>
#include <ad_tensor/dev/op_enum.hpp>
#include <ad_tensor/dev/to_string.hpp>
//
namespace ad_tensor { namespace dev { // ad_tensor::dev
//
// BEGIN_SRC_GEN_BINARY
std::string src_gen_unary(
    size_t                                                op_index        ,
    vitype_t                                              op_vitype       ,
    const agraph_t&                                       agraph          ,
    const std::function< std::string(size_t, vitype_t) >& tensor_src      )
{   // END_SRC_GEN_BINARY
    assert( op_vitype==vitype_t::parameter || op_vitype==vitype_t::variable );
    //
    // string
    using std::string;
    //
    // arg_start
    size_t arg_start = agraph.m_arg_start[op_index];
    //
#ifndef NDEBUG
    size_t n_arg = agraph.m_arg_start[op_index+1] - arg_start;
    assert( n_arg == 1 && "add: n_arg != 1" );
# endif
    //
    // operand_src
    size_t   operand_index  = agraph.m_arg_value[arg_start];
    vitype_t operand_vitype = agraph.m_arg_type[arg_start];
    string   operand_src    = tensor_src(operand_index, operand_vitype);
    //
    // target_src
    string target_src = tensor_src(op_index, op_vitype);
    //
    // op_enum
    op_enum_t op_enum = agraph.m_op_seq[op_index];
    //
    // src
    string src;
    switch( op_enum ) {
        //
        // exp
        case op_enum_t::exp: {
            constexpr const char* fmt = "{} = {}.exp();";
            src = std::format(fmt, target_src, operand_src);
        }
        break;
        //
        // cos
        case dev::op_enum_t::cos: {
            constexpr const char* fmt = "{} = {}.cos();";
            src = std::format(fmt, target_src, operand_src);
        }
        //
        // sin
        case dev::op_enum_t::sin: {
            constexpr const char* fmt = "{} = {}.sin();";
            src = std::format(fmt, target_src, operand_src);
        }
        //
        // minus
        case op_enum_t::minus: {
            constexpr const char* fmt = "{} = - {};";
            src = std::format(fmt, target_src, operand_src);
        }
        break;
        //
        // inverse
        case op_enum_t::inverse: {
            constexpr const char* fmt = "{} = {}.inverse();";
            src = std::format(fmt, target_src, operand_src);
        }
        break;
        //
        // logdet
        case op_enum_t::logdet: {
            constexpr const char* fmt = "{} = {}.logdet();";
            src = std::format(fmt, target_src, operand_src);
        }
        break;
        //
        default: {
            std::cerr << "src_gen_unary: the " << to_string(op_enum);
            std::cerr << " is not implemented\n";
            assert(false);
        }
    }
    return src;
}
} } // ad_tensor::dev
