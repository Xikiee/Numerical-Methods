import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.animation import FuncAnimation

######################################################## Step 1 ########################################################
k_3 = 0.01 #L^2 mol^-2 s^-1

def func(t,c):
  dca_dt = -k_3*c**3  #it is C^3 because it is a 3rd order reaction
  return dca_dt

######################################################## Step 2 ########################################################

#creating the analitical solution

#original function: dca_dt = -k3*ca^3                                       
#integrate this function by seperation of variables
#this results in: Ca = (c0/(2 * k3 *(t - t0)*c0**2 + 1))**1/2


def analytical_solution(span, c_0, n, k):
  c_a = []
  time = np.linspace(span[0], span[1], n+1) #creating points on a time vector
  for t in time:
      if t == span[0]: #making the first value c_0
          c_a.append(c_0)
      else:
          c = 1/(2*k*(t-span[0]) + c_0**-2)**(0.5) #creating the concentrations
          c_a.append(c)
  return time, c_a


c_a_int = 1 #assumption made, a value taken just to simulate the reaction
an_sol_t, an_sol_c = analytical_solution([0, 1000], c_a_int, 1000, k_3) #using theoretical c_0, and the given k_3

plt.plot(an_sol_t, an_sol_c) #plotting what the concentration curve would look like
plt.xlabel('Time [s]')
plt.ylabel('Concentration of A [mol/L]')
plt.suptitle('Concentration of A Over Time', fontweight = 'bold')
plt.grid()
plt.show()

######################################################## Step 3 ########################################################

#dca_dt = -k_3*c_a

#making a plotting function
def plot_fig(n, data_x, data_y, x_name, y_name, title, legends = None, lim = None):
 if n>1:
      for i in range(n):
          if legends is not None:
             plt.plot(data_x[i], data_y[i], label = legends[i])
          else:
              plt.plot(data_x[i], data_y[i])
      if legends is not None:
          plt.legend(loc = 'upper right')
          


 else:
     plt.plot(data_x, data_y)
 plt.xlabel(f'{x_name}')
 plt.ylabel(f'{y_name}')
 plt.title(f'{title}', fontweight = 'bold')
 if lim is not None:
    plt.xlim(lim[0], lim[1])
 plt.grid()
 plt.show()


t_span = [0,1000]
t_span_range = np.linspace(t_span[0],t_span[1], 1001)
sol = solve_ivp(func, t_span, [c_a_int], method='RK45', t_eval=t_span_range)  #the y initial condition has to be in array format

#finding the the difference in the y values
y_diff = sol.y[0, :] - an_sol_c

#making a subplot
def subplot_comparison(x1, y1, label_1, x2, y2, label_2, x3, y3, label_3):
  fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

  # Plotting subplot of the two data sets
  ax[0].plot(x1, y1,'o-', color = 'orange' ,label= label_1)
  ax[0].plot(x2, y2, '-', color = 'blue',  label= label_2)
  ax[0].set_xlabel('Time (s)')
  ax[0].set_ylabel('Concentration (mol/L)')
  ax[0].set_title(f'{label_1} vs {label_2} Solution',  fontweight='bold')
  ax[0].legend()
  ax[0].grid()

  # Plotting subplot of the difference
  ax[1].plot(x3, y3, label= label_3)
  ax[1].set_xlabel('Time (s)')
  ax[1].set_ylabel('Concentration Difference (mol/L)')
  ax[1].set_title(f'{label_1} vs {label_2} Solution Difference',  fontweight='bold')
  ax[1].legend()
  ax[1].grid()

  plt.tight_layout()
  plt.show()


subplot_comparison(sol.t, sol.y[0,:], 'Numerical', an_sol_t, an_sol_c, 'Analytical', t_span_range, y_diff, 'Concentration Difference')


######################################################## Step 4 ########################################################

def first_order_euler(fun, tspan, y0, n= 100):
  dt = (tspan[1] - tspan[0])/n 
  t = np.linspace(tspan[0], tspan[1], n+1)
  c = np.zeros(n+1)
  c[0] = y0
  for i in range(n):
      k1 = fun(t[i], c[i])
      c[i+1] = c[i] + dt*k1
  return t,c

t_span_2 = [0,10]

t_euler, c_euler = first_order_euler(func, t_span_2, 1, 10000) #veryfying with a time step of 0.001s
an_sol_t2, an_sol_c2 = analytical_solution(t_span_2, c_a_int, 10000, k_3)
y_diff_euler = an_sol_c2 - c_euler
t_span_range2 = np.linspace(t_span_2[0],t_span_2[1], 10001)

# making subplots
subplot_comparison(t_euler, c_euler, 'Euler', an_sol_t2, an_sol_c2, 'Analytical', t_span_range2, y_diff_euler, 'Concentration Difference')


######################################################## Step 5 ########################################################

error = []
an_sol_error = []
euler_sol_error = []
c_0_error = 9 #higher initial concentration used to allow for the difference between the methods to show more

n_val = np.arange(5,150,1)
# 1 to 25 as a timestep of 0 will just be the initial values which are the boundary conditions given thus error will be 0 either way
for n in range (len(n_val)):
   #analytical solution
   c_an = analytical_solution(t_span_2, c_0_error, n_val[n], k_3)[1][-1]
   an_sol_error.append(c_an)
   #euler method solution
   c_e = first_order_euler(func, t_span_2, c_0_error, n_val[n])[1][-1]
   euler_sol_error.append(c_e)
   # Error list
   error.append((np.abs(c_e - c_an)/c_an))

# rate of convergence
r = []
for i in range (1,len(error)):
    r_val = np.log(error[i] /error[i-1])/np.log(n_val[i-1]/n_val[i])
    r.append(r_val)

plot_fig(1, n_val, error, 'Number of Time Steps (N)', 'Error', 'Error as Number of Time Steps Increases')

plot_fig(1, n_val[1:], r, 'Number of Time Steps (N)', 'Rate of convergence', 'Rate of convergence as Number of Time Steps Increases')
# rate aproaches 1 which is expected of a first order euler. 
# first value is not taken as it does not make sense to calculate the convergance for the first point

# It can be seen that at 40 number of time steps for a range of 100 seconds the error graph aproaches 0,
# therefore the minimum number of time steps for 100 seconds is 40. This can then calculate the maxium time step size
# which is 100/40 = 2.5 seconds. This is of course more specific to this case with a relitivly small inital concentration and a small k value
print(f'The maximum time step size is 2.5 seconds')

########## Alternative code when finding error without analytical solution ##########
#ca initial - ca final = conversion
#error = conversion analytical - conversion numberical/ conversion analitical

# doing with large numbers like 10000,1000,100 or even 50 did not show the change in error enough
# explain how it does not change for large c_a_int values
# the plot after 25 platoes ---> not very helpful

# conv_euler = []
# conv_analytical = []
# for n in range(1,25):
#   conv_a = c_a_int - analytical_solution(t_span_2, c_a_int, n, k_3)[1][-1]
#   conv_analytical.append(conv_a)
#   conv_e = c_a_int - first_order_euler(func, t_span_2, 1, n)[1][-1]
#   conv_euler.append(conv_e)

# error = []
# for c_e, c_a in zip(conv_euler, conv_analytical):
#   if c_a != 0:
#       error.append(abs(c_e - c_a) / c_a)
#   else:
#       error.append('undefined')

# plot_fig(1, np.arange(1,25), error, 'Number of Time Steps (N)', 'Error', 'Error as Number of Time Steps Increases')

########### End alternative code ###########

######################################################## Step 6 ########################################################

# Assume the values below as the consants
a =  3.1
density = 1.25 #kg/ m^3
c_p = 1200 #J /kg/K
enthalpy = -184 * 10**3 #Jmol_1
e_a = 25.8 * 10**3 #J/mol
r = 8.314 #j/mol

# assume below are the initial conditions
c_int_2 = 10 #mol /m^3
temp_int_2 = 313 #K

# Time span range, was taken after seeing that the graph plateauing at around 25 seconds
t_span_3 = [0,50] 
t_span_range3 = np.linspace(t_span_3[0],t_span_3[1], 51)

# definition function of q1 used again as it is the same one as this question

def multi_ode(t,variable):
    k_3 = a**(-e_a/r/variable[1]) #Variable 1 is the temperature variable
    dca_dt = -k_3*variable[0]**3 #variable 0 is the concentration variable
    dT_dt = -dca_dt*-enthalpy/density/c_p
    return [dca_dt, dT_dt]

sol_multi = solve_ivp(multi_ode, t_span_3, [c_int_2,temp_int_2], method='RK45', t_eval=t_span_range3)

#Plotting the solution to see the answer and decide for reasonable time span as well as to visualize
plot_fig(1, sol_multi.t , sol_multi.y[0], 'Time [s]', 'Concentration [mol/m^3]', 'Concentration Over Time Using Numerical Method for Multiple ODEs', legends = None)
plot_fig(1, sol_multi.t , sol_multi.y[1], 'Time [s]', 'Temperature [K]', 'Temperature Over Time Using Numerical Method for Multiple ODEs', legends = None)

######################################################## Step 7 ########################################################

def first_order_euler_system(fun, tspan, y0, J, n= 100):
  dt = (tspan[1] - tspan[0])/n 
  t = np.linspace(tspan[0], tspan[1], n+1)
  c = np.zeros((J, n+1))
  for j in range(J):
        c[j][0] = y0[j]  # Initial conditions
  for i in range(n):
        k1 = np.array(fun(t[i], c[:,i]))
        c[:,i+1] = c[:,i] + dt*k1
  return t,c

t_euler_multi, c_euler_multi = first_order_euler_system(multi_ode, t_span_3, [c_int_2, temp_int_2],2, 10000) #veryfying with a time step of 0.005s

#Plotting to verify that the code works and to visualize the answer 
plot_fig(1, t_euler_multi, c_euler_multi[0], 'Time [s]', 'Concentration [mol/m^3]', 'Concentration Over Time Using Euler Method for Multiple ODEs ')
plot_fig(1, t_euler_multi, c_euler_multi[1], 'Time [s]', 'Temperature [K]', 'Temperature Over Time Using Euler Method for Multiple ODEs')

######################################################## Step 8 ########################################################

# Creating a higher order solver: Rungga Kutta 2, Rungga Kutta mid, Rungga Kutta 4

def rk2_systems(fun, tspan, y0, J, n=100): #n is the number of steps
    dt = (tspan[1] - tspan[0])/n 
    t = np.linspace(tspan[0], tspan[1], n+1) 
    c = np.zeros((J,n+1))
    if J == 1:
        c[0] = y0
    else:
        for j in range (J):
            c[j][0] = y0[j]  # Initial
    for i in range(n):
        k1 = np.array(fun(t[i], c[:,i]))
        k2 = np.array(fun(t[i+1], c[:,i]+ dt*k1))
        dk = (k1 + k2)/2
        c[:,i+1] = c[:,i] + dt*dk
    return t, c

def rk2_mid_systems(fun, tspan, y0, J, n=100):
    dt = (tspan[1]-tspan[0])/n
    t = np.linspace(tspan[0], tspan[1], n+1)
    c = np.zeros((J,n+1))
    if J == 1:
        c[0] = y0
    else:
        for j in range (J):
            c[j][0] = y0[j]  # Initial
    for i in range(n):
        k1 = np.array(fun(t[i], c[:,i]))
        k2 = np.array(fun(t[i]+ 0.5*dt, c[:,i]+ 0.5*dt*k1))
        c[:, i+1] = c[:, i] + dt*k2
    return t,c

def rk4_systems(fun, tspan, y0, J, n=100): #n is the number of steps
   dt = (tspan[1] - tspan[0])/n
   t = np.linspace(tspan[0], tspan[1], n+1)
   c = np.zeros((J,n+1))
   for j in range (J):
        c[j][0] = y0[j]  # Initial
   for i in range(n):
        k1 = np.array(fun(t[i], c[:,i]))
        k2 = np.array(fun(t[i]+ 0.5*dt, c[:, i]+ 0.5*dt*k1))
        k3 = np.array(fun(t[i] + 0.5*dt, c[:, i] + 0.5*dt*k2))
        k4 = np.array(fun(t[i] + dt, c[:, i] + dt*k3))
     
        c[:, i+1] = c[:, i] + dt/6*(k1 + 2*(k2 + k3) +k4)
   return t, c

def masterfun(fun, tspan, y0, method, J, n=100):
   if method == 'rk2_systems':
        return rk2_systems(fun, tspan, y0, J, n)
   if method == 'rk2_mid_systems':
        return rk2_mid_systems(fun, tspan, y0, J, n)
   if method == 'rk4_systems':
        return rk4_systems(fun, tspan, y0, J, n)


rk2_sys_t, rk2_sys_c = masterfun(multi_ode, t_span_3, [c_int_2,temp_int_2], 'rk2_systems', 2, 100)
rk2_mid_sys_t, rk2_mid_sys_c = masterfun(multi_ode, t_span_3, [c_int_2,temp_int_2], 'rk2_mid_systems', 2, 100)
rk4_sys_t, rk4_sys_c = masterfun(multi_ode, t_span_3, [c_int_2,temp_int_2], 'rk4_systems', 2, 100)

fig_sys, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
# Plotting subplot of the two data sets

for i in range(2):
    ax[i].plot(rk2_sys_t, rk2_sys_c[i], 'ro-', label= 'RK2')
    ax[i].plot(rk2_mid_sys_t, rk2_mid_sys_c[i], 'bs-', label= 'RK2 Mid')
    ax[i].plot(rk4_sys_t, rk4_sys_c[i], 'g^-', label= 'RK4')
    ax[i].legend()
    ax[i].grid()

ax[0].set_ylabel('Concentration [mol/m^3]')
ax[0].set_title('Concentration Over Time',  fontweight='bold')

ax[1].set_xlabel('Time [s]')
ax[1].set_ylabel('Temperature [K]')
ax[1].set_title('Temperature Over Time',  fontweight='bold')

plt.tight_layout()
plt.show()

######################################################## Step 9 ########################################################

#function was defined in question 1
#analytical solution also already defined
error_2 = []
an_sol_error_2 = []
rk2_sol_error = []
c_0_error_2 = 9 #higher initial concentration used to allow for the difference between the methods to show more

n_val_2 = np.arange(5,150,1)
# 1 to 25 as a timestep of 0 will just be the initial values which are the boundary conditions given thus error will be 0 either way
for n in range (len(n_val)):
   #analytical solution
   c_an = analytical_solution(t_span_2, c_0_error_2, n_val_2[n], k_3)[1][-1]
   an_sol_error_2.append(c_an)
   #euler method solution
   c_e = rk2_systems(func, t_span_2, c_0_error_2, 1, n_val_2[n])[1][-1][-1]
   rk2_sol_error.append(c_e)
   # Error list
   error_2.append((np.abs(c_e - c_an)/c_an))

# rate of convergence
r_2 = []
for i in range (1,len(error_2)):
    r_val = np.log(error_2[i] /error_2[i-1])/np.log(n_val_2[i-1]/n_val_2[i])
    r_2.append(r_val)

print(r_2)

plot_fig(1, n_val_2, error_2, 'Number of Time Steps (N)', 'Error', 'Error as Number of Time Steps Increases for RK2')

plot_fig(1, n_val_2[1:], r_2, 'Number of Time Steps (N)', 'Rate of convergence', 'Rate of convergence for RK2 as Number of Time Steps Increases')
# convergence aproaches 2 which is expected

# It seem that time step should still be kept at minimal of 40 for a range of 100
# therefore the maximum time step size is 100/40 = 2.5 seconds. 
# This is of course more specific to this case with a relitivly small inital concentration and a small k value

######################################################## Step 10 ########################################################
#angular momentum *mass *velocity radius
# Assume masses and lengths are given
# Assume that the rope has no mass
# assume no friction
# assume no loss in energy as heat etc
m1 = 1 #kg
m2 = 1 #kg
l1 = 1 #m
l2= 1#m

# Assume g = 9.81
g = 9.81 #m/s^2

#variables are theta1, theta2, angluar momentum1, angluiar moemnutm2
def double_pen(t,v):
    d01_dt = v[2]
    d02_dt = v[3]
    delta = v[1] - v[0]
    dw1_dt = (m2*l1*(v[2]**2)*np.sin(delta)*np.cos(delta) \
       + m2*g*np.sin(v[1])*np.cos(delta) + m2*l2*(v[3]**2)*np.sin(delta) \
       - (m1+ m2)*g*np.sin(v[0])) / ((m1 + m2)*l1 - m2*l1*(np.cos(delta)**2))
    dw2_dt = (-m2*l2*(v[3]**2)*np.sin(delta)*np.cos(delta) \
        + (m1+m2)*(g*np.sin(v[0])*np.cos(delta) - l1*(v[2]**2)*np.sin(delta) \
        - g*np.sin(v[1]))) / ((m1 + m2)*l2 - m2*l2*(np.cos(delta)**2))
    return [d01_dt, d02_dt, dw1_dt, dw2_dt]


t_span_4 = [0,30]
# assume initial position is pi/2 for the first angle and pi/2 for the second angle
# as it is initially stationary it is assumed that the angular momentum is 0
double_pen_t, double_pen_v = masterfun(double_pen, t_span_4, [np.pi/2,np.pi/2, 0,0], 'rk2_mid_systems', 4, 10000)

#Plotting to visualize and verify the answer 
y_lab = ['Angle 1 [radians]', 'Angle 2 [radians]', 'Angular Momentum 1 [rad/s]', 'Angular Momentum 2 [rad/s]']
titles = ['Angle 1', 'Angle 2', 'Angular Momentum 1', 'Angular Momentum 2']

def subplot_10(values, y, t):
    fig_10, ax = plt.subplots(2,2, figsize=(10, 8), sharex=True)
    ax = ax.flatten()
    ax_num = 0
    for i in range(len(values)):
        ax[ax_num].plot(double_pen_t, values[i])
        if i == 1:
            ax[1].cla()
            ax[1].plot(double_pen_t, np.mod(double_pen_v[1] + np.pi, 2 * np.pi) - np.pi)
        ax[ax_num].set_xlabel('Time [s]')
        ax[ax_num].set_ylabel(y[i])
        ax[ax_num].set_title(t[i], fontweight = 'bold')
        ax_num += 1
    fig_10.subplots_adjust(wspace=0.3, hspace=0.2)

    plt.suptitle('Variables Over Time Using the RK2 Mid Method', fontweight = 'bold')
    plt.show()
   

subplot_10(double_pen_v, y_lab, titles)



###################### step 11

# calculating the energy budget for different methods and time steps

# defining the different time steps and methods
N_11 = [500,1000,10000]
methods = ['rk2_systems', 'rk2_mid_systems', 'rk4_systems']

#initializing a subplot for all the graphs, 3x3 grid
fig, axs = plt.subplots(3, 3, figsize=(16, 18), sharex='col', sharey='row')    
i = 0
j = 0

for n in N_11:
    for method in methods:
        double_pen_t, double_pen_v = masterfun(double_pen, t_span_4, [np.pi/2,np.pi/2, 0,0], method, 4, n)

        # Finding the X and Y positions of the pendulums
        pen1_x = l1*np.sin(double_pen_v[0]) #X is sine as the angle starts from the middle of the pendulum
        pen1_y = -l1*np.cos(double_pen_v[0])
        pen2_x = l1*np.sin(double_pen_v[0]) + l2*np.sin(double_pen_v[1])
        pen2_y = -l1*np.cos(double_pen_v[0]) - l2*np.cos(double_pen_v[1])

        #potential energy
        h_1 = -(-l1-pen1_y)
        h_2 = -(-(l1+l2)-pen2_y)

        pe_1 = (m1 * g * h_1)
        pe_2 = (m2 * g * h_2)
        pe_t = pe_1 + pe_2

        #kinetic energy
        ke_1 = 1/2*m1*(l1**2)*(double_pen_v[2]**2)
        ke_2 = 1/2*m2*(((double_pen_v[2]**2)*(l1**2)) \
                      + ((double_pen_v[3]**2)*(l2**2)) \
                        + ((2*double_pen_v[2]*l1*double_pen_v[3]*l2*np.cos(double_pen_v[0]-double_pen_v[1]))))
        ke_t = ke_1 + ke_2

        #total energy
        e_t = pe_t + ke_t
        axs[i, j].plot(double_pen_t, pe_1, label='PE 1')
        axs[i, j].plot(double_pen_t, pe_2, label='PE 2')
        axs[i, j].plot(double_pen_t, ke_1, label='KE 1')
        axs[i, j].plot(double_pen_t, ke_2, label='KE 2')
        axs[i, j].plot(double_pen_t, e_t, label='Total Energy')
        
        axs[i, j].set_title(f"Method: {method}, N: {n}")
        if i == 2:
            axs[i, j].set_xlabel('Time [s]')
        if j == 0:
            axs[i, j].set_ylabel('Energy [J]')
        axs[i, j].set_xlim([18, 22])  # Setting limit for x-axis
        axs[i,j].grid()
        j += 1
    j = 0
    i +=1

fig.subplots_adjust(wspace=0.1, hspace=0.2)

handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper right')

plt.suptitle('Energy Budget With Different Methods and Number of Time Steps', fontweight = 'bold', fontsize = 20)
plt.show()

# ####### Alternative code showing only total potential, kinetic and energy######
# fig, axs = plt.subplots(3, 3, figsize=(16, 18), sharex='col', sharey='row')    
# i = 0
# j = 0

# for n in N_11:
#     for method in methods:
#         double_pen_t, double_pen_v = masterfun(double_pen, t_span_4, [np.pi/2,np.pi/2, 0,0], method, 4, n)

#         # Finding the X and Y positions of the pendulums
#         pen1_x = l1*np.sin(double_pen_v[0]) #X is sine as the angle starts from the middle of the pendulum
#         pen1_y = -l1*np.cos(double_pen_v[0])
#         pen2_x = l1*np.sin(double_pen_v[0]) + l2*np.sin(double_pen_v[1])
#         pen2_y = -l1*np.cos(double_pen_v[0]) - l2*np.cos(double_pen_v[1])

#         #potential energy
#         h_1 = -(-l1-pen1_y)
#         h_2 = -(-(l1+l2)-pen2_y)

#         pe_1 = (m1 * g * h_1)
#         pe_2 = (m2 * g * h_2)
#         pe_t = pe_1 + pe_2

#         #kinetic energy
#         ke_1 = 1/2*m1*(l1**2)*(double_pen_v[2]**2)
#         ke_2 = 1/2*m2*(((double_pen_v[2]**2)*(l1**2)) \
#                       + ((double_pen_v[3]**2)*(l2**2)) \
#                         + ((2*double_pen_v[2]*l1*double_pen_v[3]*l2*np.cos(double_pen_v[0]-double_pen_v[1]))))
#         ke_t = ke_1 + ke_2

#         #total energy
#         e_t = pe_t + ke_t
#         axs[i, j].plot(double_pen_t, pe_1 + pe_2, label='PE')
#         axs[i, j].plot(double_pen_t, ke_1 + ke_2, label='KE')
#         axs[i, j].plot(double_pen_t, e_t, label='Total Energy')
        
#         axs[i, j].set_title(f"Method: {method}, N: {n}")
#         if i == 2:
#             axs[i, j].set_xlabel('Time [s]')
#         if j == 0:
#             axs[i, j].set_ylabel('Energy [J]')
#         axs[i, j].set_xlim([18, 22])  # Setting limit for x-axis
#         axs[i,j].grid()
#         j += 1
#     j = 0
#     i +=1

# fig.subplots_adjust(wspace=0.1, hspace=0.2)

# handles, labels = axs[0, 0].get_legend_handles_labels()
# fig.legend(handles, labels, loc='upper right')

# plt.suptitle('Energy Budget With Different Methods and Number of Time Steps', fontweight = 'bold', fontsize = 20)
# plt.show()

######### END ALTERNATIVE ##########
#energy is conserved
#periodic at first but then chaotic as time progresses

#creating an animation of the pendulum to verify if the function of step 10 works as intended 
fig, ax = plt.subplots()
pen1, = ax.plot([], [], 'bo', markersize=10)  # Pendulum 1
pen2, = ax.plot([], [], 'ro', markersize=10)  # Pendulum 2
rope1, = ax.plot([], [], 'b-')  # rope of pendulum 1
rope2, = ax.plot([], [], 'r-')  # rope of pendulum 2

#setting lables
ax.set_title('Double Pendulum Animation', fontweight = 'bold')
ax.set_xlabel('X position (m)')
ax.set_ylabel('Y position (m)')

# Setting the axes limits
ax.set_xlim(-3, 3)
ax.set_ylim(-3, 3)

def animate(i):
    pen1.set_data(pen1_x[i], pen1_y[i])
    pen2.set_data(pen2_x[i], pen2_y[i])
    rope1.set_data([0, pen1_x[i]], [0, pen1_y[i]])
    rope2.set_data([pen1_x[i], pen2_x[i]], [pen1_y[i], pen2_y[i]])
    return pen1, pen2, rope1, rope2

ani = FuncAnimation(fig, animate, frames=len(pen1_x), blit=True, interval=6)
#blit=True only redraws what changes making the animation smoother.

plt.grid()
plt.show()
