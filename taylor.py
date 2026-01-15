import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

def derive(expression_str, variable='x'):
    var = sp.symbols(variable)
    expr = sp.sympify(expression_str)
    derivative_expr = sp.diff(expr, var)
    
    raw_func = sp.lambdify(var, derivative_expr, modules='numpy')
    
    def safe_func(x_vals):
        result = raw_func(x_vals)
        if np.ndim(result) == 0:
            return np.full_like(x_vals, result)
        return result
        
    return safe_func

def get_taylor_function(expression_str, order=10, center=0, variable='x'):
    x = sp.symbols(variable)
    expr = sp.sympify(expression_str)
    
    taylor_expr = expr.series(x, x0=center, n=order + 1).removeO()
    
    raw_func = sp.lambdify(x, taylor_expr, modules='numpy')
    
    def safe_func(x_vals):
        result = raw_func(x_vals)
        if np.ndim(result) == 0:
            return np.full_like(x_vals, result)
        return result
        
    return safe_func


x = np.linspace(-10, 10, 1000)


func = "sin(x**2)"
func_num = np.vectorize(sp.lambdify('x', func, modules="numpy"))
y = func_num(x)
xtaylor = get_taylor_function(func)
y1 = xtaylor(x)


plt.plot(x, y, label="original function")
plt.plot(x, y1, label="taylor series of function")
plt.grid(True)
plt.title("Function plot")
plt.xlabel("x Axis")
plt.ylabel("y Axis")

plt.ylim(-5, 5)
plt.show()

