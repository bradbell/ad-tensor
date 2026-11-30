// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
#include <ad_tensor/adten.hpp>
#include <ad_tensor/dev/tape.hpp>
#include <ad_tensor/dev/op_enum.hpp>
#include <ad_tensor/dev/agraph.hpp>
#include <ad_tensor/dev/user_assert.hpp>
/*
------------------------------------------------------------------------------
{xrst_begin adten_unary usr}
{xrst_spell
    exp
    aresult
    logdet
}

AD Tensor Unary Operators
#########################

Syntax
******
{xrst_code cpp}
    aresult = adten.unary_function()
{xrst_code}

adten
*****
is a ``const adten_t&`` object.

unary_function
**************
is one of the following unary functions:
{xrst_comment BEGIN_SORT_THIS_LINE_PLUS_1}
cos,
exp,
inverse,
logdet,
sin,
{xrst_comment END_SORT_THIS_LINE_MINUS_1}

aresult
*******
is the result of the unary function for this adten object.

Example
*******
{xrst_comment BEGIN_SORT_THIS_LINE_PLUS_2}
{xrst_toc_table
    examples/adten/unary/cos.cpp
    examples/adten/unary/exp.cpp
    examples/adten/unary/inverse.cpp
    examples/adten/unary/logdet.cpp
    examples/adten/unary/sin.cpp
}
{xrst_comment END_SORT_THIS_LINE_MINUS_2}

{xrst_end adten_unary}
-------------------------------------------------------------------------------
{xrst_begin adten_unary_dev dev}

Compute and Record Unary Operators
##################################

Prototype
*********
{xrst_literal ,
    BEGIN_UNARY, END_UNARY
}

Recording
*********
If this thread's tape is recording, and the result is (is not) a constant,
the constant is added to the tape (the operation is added to the tape).

Operation
*********
If this thread's tape is recording and the result is a parameter (variable)
the following is added to the parameter (variable) acyclic graph:

.. csv-table::
    :header-rows: 1

    arg_index, arg_value,            arg_type
    start + 0, operand index,        operand AD type

where start is the length of arg_value and arg_type before this call to
``adten_t::unary`` .

{xrst_end adten_unary_dev}
*/
namespace ad_tensor { // Begin ad_tensor::dev
// BEGIN_UNARY
adten_t adten_t::unary( dev::op_enum_t op_enum, const adten_t& operand )
// END_UNARY
{
    //
    // res_at_ten
    at::Tensor res_at_ten;
    switch(op_enum) {
        //
        // exp
        case dev::op_enum_t::exp:
        res_at_ten = operand.at_ten().exp();
        break;
        //
        // cos
        case dev::op_enum_t::cos:
        res_at_ten = operand.at_ten().cos();
        break;
        //
        // sin
        case dev::op_enum_t::sin:
        res_at_ten = operand.at_ten().sin();
        break;
        //
        // logdet
        case dev::op_enum_t::logdet:
        res_at_ten = operand.at_ten().logdet();
        break;
        //
        // inverse
        case dev::op_enum_t::inverse:
        res_at_ten = operand.at_ten().inverse();
        break;
        //
        default:
        assert( false && "adten_t::unary: invalid value for op_enum");
    }
    //
    // tape
    dev::tape_t& tape = dev::this_threads_tape();
    if( ! tape.m_recording )
        return adten_t( res_at_ten );
    dev::user_assert( operand.m_tape_id == tape.m_tape_id ,
        "unary operand's tape is not tape that is recording"
    );
    //
    // res_vitype
    vitype_t res_vitype = operand.m_vitype;
    //
    // res_tape_id
    size_t res_tape_id = tape.m_tape_id;
    //
    // res_index
    size_t res_index;
    //
    if(res_vitype == vitype_t::constant ) {
        // res_index, tape.m_con_vec
        res_index = tape.m_con_vec.size();
        tape.m_con_vec.push_back( res_at_ten.clone() );
    } else {
        //
        // agraph
        dev::agraph_t* agraph = nullptr;
        if( res_vitype == vitype_t::parameter )
            agraph = &tape.m_par;
        else {
            assert( res_vitype == vitype_t::variable  &&
                "unary operand is not constant, parameter, or variable"
            );
            agraph = &tape.m_var;
        }
        //
        // res_index, agraph
        res_index       = agraph->m_op_seq.size();
        agraph->m_op_seq.push_back( op_enum);
        agraph->m_arg_start.push_back( agraph->m_arg_value.size() );
        //
        agraph->m_arg_value.push_back( operand.m_index );
        agraph->m_arg_type.push_back( operand.m_vitype );
    }
    return adten_t(res_tape_id, res_index, res_at_ten, res_vitype);
}
// ---------------------------------------------------------------------------
} // End ad_tensor
