// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
{xrst_begin conj_grad usr}
{xrst_spell
    hpp
    eval
}

A Vector of Tensor Conjugate Gradient Utility
#############################################

Include File
************
examples/lib/conj_grad.hpp

Syntax
******
::

    auto [stop_point, n_iter, grad_sq] = conj_grad(
        adfn, start_point, max_itr, max_line, max_bracket, tolerance
    )

Prototype
*********
{xrst_literal ,
    BEGIN_CONJ_GRAD, END_CONJ_GRAD
}

Purpose
*******
Determine an approximate minimizer of the loss function.

vector
******
{xrst_literal ,
    BEGIN_VECTOR, END_VECTOR
}

adfn
****
is the objective function we are optimizing.
This vector must have one tensor and that tensor must have one element.

start_point
***********
is the starting point for the optimization.

max_itr
*******
is the maximum number of iterations to preform.
If max_itr is zero, stop_point will be equal to start_point.

max_line
********
Each conjugate gradient iteration corresponds to up to max_line line searches.
The search direction is reset to the negative gradient once every
max_line line searches (or more often in some cases).


max_bracket
***********
is the maximum number of evaluations of loss to use to bracket
the minimum during a line search.

tolerance
*********
is the convergence tolerance.
The algorithm succeeds if
::

    || gradient of adfn( stop_point ) ||^2 < tolerance


stop_point
**********
is the best approximate minimuzer of the loss that this routine found.

n_iter
******
        size_t  line_cur = 0;
        while( lin
is the number of iterations used by this routine.

grad_sq
*******
is the norm of the gradient at the approximate minimizer; i.e., stop_point.
If grad_sq > tolerance, the optimization failed.

#.  If the optimization fails and n_iter == max_itr,
    more iteratios are required for convergence.

#.  If the optimization fails and n_iter < max_itr,
    the line search algorithm is unable to find a new point with a lower
    function value.
*/
#include <gtest/gtest.h>
#include <ad_tensor/ad_tensor.hpp>
#include "line_search.hpp"

namespace {
    // BEGIN_VECTOR
    using ad_tensor::vector;
    // END_VECTOR
    //
    // domain
    vector<at::Tensor> domain(
        const vector<at::Tensor>& start     ,
        const vector<at::Tensor>& direction ,
        double                    step      ) {
        vector<at::Tensor> x( start.size() );
        for(size_t i = 0; i < x.size(); ++i) {
            at::Tensor step_ten = torch::tensor(step).type_as(start[0]);
            x[i] = start[i] + step_ten * direction[i];
        }
        return x;
    }
    //
    // norm_sq
    double norm_sq(
        const vector<at::Tensor>& grad     ) {
        double grad_sq = 0.0;
        for(size_t i = 0; i < grad.size(); ++i) {
            grad_sq += grad[i].sum().item<double>();
        }
        return grad_sq;
    }
    // gradient
    std::tuple<double, vector<at::Tensor>> gradient(
        const ad_tensor::adfn_t&    adfn      ,
        const vector<at::Tensor>&   point     ) {
        //
        vector<at::Tensor> var_all = adfn.forward_var(point);
        vector<at::Tensor> range   = adfn.get_range(var_all);
        //
        assert( range.size() == 1 );
        assert( range[0].numel() == 1 );
        //
        double loss                = range[0].item<double>();
        vector<at::Tensor> rng_der = { torch::tensor( 1.0 ) };
        vector<at::Tensor> grad    = adfn.reverse_der(rng_der, var_all);
        return std::tuple< double, vector<at::Tensor> >(loss, grad);
    }
}

// BEGIN_CONJ_GRAD
std::tuple< vector<at::Tensor>, size_t, double> conj_grad(
    const ad_tensor::adfn_t&   adfn,
    const vector<at::Tensor>&  start_point ,
    size_t                     max_itr     ,
    size_t                     max_line    ,
    size_t                     max_bracket ,
    double                     tolerance   )
{
    assert( adfn.n_range() == 1 );
    assert( max_itr >= 0 );
    assert( max_bracket >= 2 );
    assert( tolerance > 0.0 );
    // END_CONJ_GRAD
    //
    // loss
    auto loss = [&adfn](const vector<at::Tensor>& point) {
        vector<at::Tensor> var_all = adfn.forward_var(point);
        vector<at::Tensor> range   = adfn.get_range(var_all);
        assert( range.size() == 1 );
        assert( range[0].numel() == 1 );
        return range[0].item<double>();
    };
    //
    // point_cur, loss_cur, grad_cur, itr_cur, step_out
    vector<at::Tensor> point_cur = start_point;
    double             loss_cur;
    vector<at::Tensor> grad_cur;
    std::tie(loss_cur, grad_cur) = gradient(adfn, point_cur);
    size_t             itr_cur   = 0;
    double             step_out  = 1.0;
    //
    while(itr_cur < max_itr) {
        //
        // dir_cur, line_cur, continue_line
        vector<at::Tensor> dir_cur( grad_cur.size() );
        for(size_t i = 0; i < grad_cur.size(); ++i) {
            dir_cur[i] = - grad_cur[i];
        }
        size_t     line_cur      = 0;
        bool       continue_line = true;
        //
        while( continue_line ) {
            // grad_sq
            double grad_sq = norm_sq( grad_cur );
            if( grad_sq <= tolerance ) {
                return std::tuple<vector<at::Tensor>, size_t, double> (
                    point_cur, itr_cur, grad_sq
                );
            }
            //
            // loss_cur, step_out, n_eval, quadratic
            double step_in = step_out;
            size_t n_eval;
            bool   quadratic;
            std::tie(loss_cur, step_out, n_eval, quadratic) = line_search(
                loss, point_cur, dir_cur, loss_cur, step_in, max_bracket
            );
            if( step_out == 0.0 ) {
                if( line_cur == 0 ) {
                    return std::tuple<vector<at::Tensor>, size_t, double> (
                        point_cur, itr_cur, grad_sq
                    );
                }
                // continue_line
                continue_line = false;
            } else {
                // line_cur, point_cur, loss_cur, grad_cur
                line_cur += 1;
                point_cur = domain(point_cur, dir_cur, step_out);
                std::tie(loss_cur, grad_cur) = gradient(adfn, point_cur);
                //
                if( ! quadratic || line_cur == max_line ) {
                    // continue_line
                    continue_line = false;
                } else {
                    //
                    // dir_cur
                    double             grad_sq_prev = grad_sq;
                    vector<at::Tensor> dir_prev     = dir_cur;
                    grad_sq                         = norm_sq(grad_cur);
                    double             beta         = grad_sq / grad_sq_prev;
                    for(size_t i = 0; i < dir_cur.size(); ++i) {
                        dir_cur[i] = beta * dir_prev[i] - grad_cur[i];
                    }
                }
            }
        }
        ++itr_cur;
    }
    double grad_sq = norm_sq(grad_cur);
    return std::tuple<vector<at::Tensor>, size_t, double> (
        point_cur, itr_cur, grad_sq
    );
}
