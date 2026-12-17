// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
{xrst_begin conj_grad usr}
{xrst_spell
    hpp
    iter
    adfn
    line line
}

A Vector of Tensor Conjugate Gradient Utility
#############################################

Include File
************
examples/lib/conj_grad.hpp

Syntax
******
::

    auto [stop_point, n_iter, norm_grad] = conj_grad(
        adfn, start_point, max_iter, max_line, max_bracket, tolerance, trace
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

max_iter
********
is the maximum number of iterations to preform.
If max_iter is zero, stop_point will be equal to start_point.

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

    The norm of the gradient of adfn( stop_point ) < tolerance

trace
*****
If trace is true, a trace of the optimization is printed on standard output.

stop_point
**********
is the best approximate minimizer of the loss that this routine found.

n_iter
******
is the number of iterations used by this routine.

norm_grad
*********
is the norm of the gradient at the approximate minimizer; i.e., stop_point.
If norm_grad > tolerance, the optimization failed.

#.  If the optimization fails and n_iter == max_iter,
    more iterations are required for convergence.

#.  If the optimization fails and n_iter < max_iter,
    the line search algorithm is unable to find a new point with a lower
    function value.

Example
*******
{xrst_literal ,
    BEGIN_EXAMPLE, END_EXAMPLE
}

{xrst_end conj_grad}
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
        const vector<at::Tensor>& v ) {
        double sum_sq = 0.0;
        for(size_t i = 0; i < v.size(); ++i) {
            sum_sq += (v[i] * v[i]).sum().item<double>();
        }
        return sum_sq;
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
    size_t                     max_iter    ,
    size_t                     max_line    ,
    size_t                     max_bracket ,
    double                     tolerance   ,
    bool                       trace       )
{
    assert( adfn.n_range() == 1 );
    assert( max_iter >= 0 );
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
    // point_cur, loss_cur, grad_cur, iter_cur, step_out
    vector<at::Tensor> point_cur = start_point;
    double             loss_cur;
    vector<at::Tensor> grad_cur;
    std::tie(loss_cur, grad_cur) = gradient(adfn, point_cur);
    size_t             iter_cur  = 0;
    double             step_out  = 1.0;
    //
    while(iter_cur < max_iter) {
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
            // grad_sq, norm_grad
            double grad_sq    = norm_sq( grad_cur );
            double norm_grad  = std::sqrt(grad_sq);
            if( trace ) {
                std::cout << std::format(
                    "loss = {}, |grad| = {}, step = {}, iter_cur = {}\n",
                    loss_cur, norm_grad, step_out, iter_cur
                );
            }
            if( norm_grad <= tolerance ) {
                return std::tuple<vector<at::Tensor>, size_t, double> (
                    point_cur, iter_cur, norm_grad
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
                        point_cur, iter_cur, norm_grad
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
        ++iter_cur;
    }
    double grad_sq = norm_sq(grad_cur);
    return std::tuple<vector<at::Tensor>, size_t, double> (
        point_cur, iter_cur, grad_sq
    );
}
//
// BEGIN_EXAMPLE
TEST(examples_lib, conj_grad) {
    //
    // adten_t, adfn_t
    using adten_t = ad_tensor::adten_t;
    using adfn_t  = ad_tensor::adfn_t;
    //
    // nx, x
    size_t nx = 4;
    vector<at::Tensor> x(nx);
    for(size_t j = 0; j < nx; ++j) {
        x[j] = torch::tensor( 1.0 );
    }
    //
    // adfn
    vector<adten_t> ax     = adten_t::start_recording(x);
    adten_t         asum   = adten_t( torch::tensor(0.0) );
    adten_t         a10    = adten_t( torch::tensor(10.0) );
    adten_t         apow10 = adten_t( torch::tensor(1.0) );
    for(size_t j = 0; j < nx; ++j) {
        asum   += apow10 * ax[j] * ax[j];
        apow10 *= a10;
    }
    vector<adten_t> ay = { asum };
    adfn_t adfn = adten_t::stop_recording(ay, "adfn");
    //
    // start_point
    vector<at::Tensor> start_point;
    for(size_t j = 0; j < nx; ++j) {
        start_point.push_back( torch::tensor(2.0) );
    }
    // max_iter, max_line, max_bracket, tolerance
    size_t max_iter    = 20;
    size_t max_line    = nx + 1;
    size_t max_bracket = 10;
    double tolerance   = 1e-4;
    bool   trace       = false;
    //
    auto [stop_point, n_iter, grad_sq] = conj_grad(
        adfn, start_point, max_iter, max_line, max_bracket, tolerance, trace
    );
    for(size_t j = 0; j < nx; ++j) {
        EXPECT_TRUE( std::abs( stop_point[j].item<double>() ) < tolerance );
    }
}
// END_EXAMPLE
