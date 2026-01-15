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

func = "x^2"

x = np.linspace(-10, 10, 400)
y = x**2
xderive = derive(func)
y1 = xderive(x)


plt.plot(x, y, label="original function")
plt.plot(x, y1, label="derivative of function")
plt.grid(True)
plt.title("Function plot")
plt.xlabel("x Axis")
plt.ylabel("y Axis")

plt.show()

