// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
#include <ad_tensor/dev/to_string.hpp>
//
namespace ad_tensor { namespace dev {
    //
    // vitype
    std::string to_string( vitype_t vitype)
    {   switch(vitype) {
            case vitype_t::constant:        return "con";
            case vitype_t::parameter:       return "par";
            case vitype_t::variable:        return "var";
            case vitype_t::int64vector:     return "int64_vec";
            case vitype_t::none:      return "none";
            default:
            assert( false && "to_string(vitype): unexpected vitype" );
        }
        return "";
    }
    //
    // op_enum
    std::string to_string( op_enum_t op_enum) {
        switch(op_enum) {
            // BEGIN_SORT_THIS_LINE_PLUS_1
            case op_enum_t::add:              return "add";
            case op_enum_t::bucketize:        return "bucketize";
            case op_enum_t::call:             return "call";
            case op_enum_t::call_result:      return "call_result";
            case op_enum_t::cat:              return "cat";
            case op_enum_t::conv1d:           return "conv1d";
            case op_enum_t::conv_transpose1d: return "conv_transpose1d";
            case op_enum_t::cos:              return "cos";
            case op_enum_t::div:              return "div";
            case op_enum_t::dom:              return "dom";
            case op_enum_t::eq:               return "eq";
            case op_enum_t::exp:              return "exp";
            case op_enum_t::expand:           return "expand";
            case op_enum_t::flip:             return "flip";
            case op_enum_t::ge:               return "ge";
            case op_enum_t::gt:               return "gt";
            case op_enum_t::index:            return "index";
            case op_enum_t::index_put:        return "index_put";
            case op_enum_t::inverse:          return "inverse";
            case op_enum_t::le:               return "le";
            case op_enum_t::logdet:           return "logdet";
            case op_enum_t::lt:               return "lt";
            case op_enum_t::matmul:           return "matmul";
            case op_enum_t::maximum:          return "maximum";
            case op_enum_t::minimum:          return "minimum";
            case op_enum_t::minus:            return "minus";
            case op_enum_t::mul:              return "mul";
            case op_enum_t::ne:               return "ne";
            case op_enum_t::pad:              return "pad";
            case op_enum_t::sin:              return "sin";
            case op_enum_t::slice:            return "slice";
            case op_enum_t::solve:            return "solve";
            case op_enum_t::split:            return "split";
            case op_enum_t::split_result:     return "split_result";
            case op_enum_t::sub:              return "sub";
            case op_enum_t::sum:              return "sum";
            case op_enum_t::transpose:        return "transpose";
            case op_enum_t::view:             return "view";
            // END_SORT_THIS_LINE_MINUS_1
            default:
            assert( false && "to_string(op_enum): unexpected op_enum value");
            return "Error in dev::to_string(op_enum)";
        }
    }
    //
    // IntArrayRef
    std::string to_string(const c10::IntArrayRef& shape) {
        std::string res = "(";
        for(size_t i = 0; i < shape.size(); ++i) {
            res += std::to_string( shape[i] );
            if( i + 1 < shape.size() )
                res += ", ";
        }
        res += ")";
        return res;
    }
    //
    // ArrayRef<size_t>
    std::string to_string(const c10::ArrayRef<size_t>& vec) {
        std::string res = "(";
        for(size_t i = 0; i < vec.size(); ++i) {
            res += std::to_string( vec[i] );
            if( i + 1 < vec.size() )
                res += ", ";
        }
        res += ")";
        return res;
    }
    //
    // at::Tensor
    std::string to_string(const at::Tensor& tensor) {
        if( ! tensor.defined() ) {
            return "not defined";
        }
        //
        // length
        int64_t length = size_t( tensor.numel() );
        //
        // vector_view
        at::Tensor vector_view = tensor.contiguous().view(length);
        //
        // res
        std::string res = c10::toString( tensor.scalar_type() );
        //
        // res
        res += " " + to_string( tensor.sizes() );
        //
        // res
        res += "[";
        for(int64_t i = 0; i < length; ++i) {
            // TODO: better conversion of more types; e.g., kChar.
            switch( tensor.scalar_type() ) {
                case torch::kShort:
                case torch::kInt:
                case torch::kLong:
                case torch::kHalf:
                res += std::to_string(vector_view[i].item<int64_t>());
                break;

                default:
                res += std::to_string(vector_view[i].item<double>());
            }
            if( i + 1 < length )
                res += ", ";
        }
        res += "]";
        return res;
    }
    //
    // adten_t
    std::string to_string(const adten_t& atensor) {
        return to_string( atensor.at_ten() );
    }
    //
    // vector<bool>
    std::string to_string(const vector<bool>& vec) {
        std::string res = "[ ";
        for(size_t i = 0; i < vec.size(); ++i) {
            if( vec[i] ) {
                res += "T";
            } else {
                res += "F";
            }
            if( i + 1 < vec.size() ) {
                res += ", ";
            }
        }
        res += " ]";
        return res;
    }
    //
    // vector<int64_t>
    std::string to_string(const vector<int64_t>& vec) {
        std::string res = "[ ";
        for(size_t i = 0; i < vec.size(); ++i) {
            res += std::to_string( vec[i] );
            if( i + 1 < vec.size() ) {
                res += ", ";
            }
        }
        res += " ]";
        return res;
    }
    //
    // vector<at::Tensor>
    std::string to_string(const vector<at::Tensor>& vec) {
        std::string res;
        for(size_t i = 0; i < vec.size(); ++i) {
            res += "[" + std::to_string(i) + "] = " + to_string(vec[i]) + "\n";
        }
        return res;
    }
    //
    // vector<adten_t>
    std::string to_string(const vector<adten_t>& vec) {
        std::string res;
        for(size_t i = 0; i < vec.size(); ++i) {
            res += "[" + std::to_string(i) + "] = " + to_string(vec[i]) + "\n";
        }
        return res;
    }
    //
    // sparsity_t
    std::string to_string(const sparsity_t& depend) {
        //
        std::string res;
        res += "[";
        for(size_t k = 0; k < depend.size(); ++k) {
            auto [i, j] = depend[k];
            res += "(" + std::to_string(i) + "," + std::to_string(j) + ")";
            if( k + 1 < depend.size() ) {
                res += ", ";
            }
        }
        res += "]";
        return res;
    }
} }
