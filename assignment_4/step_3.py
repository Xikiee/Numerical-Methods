import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sps
import scipy.sparse.linalg as spss

flow_n = -11.2*(10**-4) #[m^3s^-1] flow of nitrogen, negative as flowing opposite to previous

#assume reaction stops as soon as the flow is reversed
# amount of A lost = amount of A in the reactor at the time flushing begins
# to obtaine this we need to integrate over the length of the reactor

########### part a

#implement the simpson ntegration scheme as a generic function, accepting (x,y)

def simpson(x, y):
    sum = 0
    dx = (x[1]-x[0])
    for i in range(len(x)):
        if i>0 and i<len(x)-1:
            sum += (dx/6) * (y[i-1]+4*y[i]+y[i+1])
    return sum

##### Order of convergence
# the function y = sin(x) has an intergal equal of 2 from x = (0,pi)

# creating the x and y values of the function y=sin(x) in domain of 0,pi

N = np.linspace(2,100,100, dtype=int)

solution_list = []
error_list = []
r = ['nan']

for i in range (len(N)):
    x_ex = np.linspace(0,np.pi,N[i])
    y_ex = np.sin(x_ex)
    approx_sol = simpson(x_ex,y_ex)
    solution_list.append(approx_sol)
    error = np.abs((approx_sol - 2)/2)
    error_list.append(error)
    if i> 0:
        r.append(np.log(error_list[i]/error_list[i-1])/np.log(N[i-1] / N[i]))


plt.plot(N[1:],r[1:], label = 'Rate of Convergence') #first value is nan, only plotting after the first one
plt.plot(N[1:],error_list[1:], label = 'Relative Error')
plt.title('Simposons Rule', fontweight = 'bold')
plt.xlabel('Number of Steps')
plt.ylabel('Value')
plt.legend()
plt.grid()
plt.show()

####### Part B

#compute the loss of A in moles when flushing
#as reactor reaches steady state by 4 seconds, the concentration values at 4 seconds should be the same as it would be at 1 hour

#using 100 grid points and 1000 timesteps
nx = 100
nt = 1000


x_end = 1 # meter
tend = 4


dx = x_end/nx
dt = tend/nt


d = 1e-3
c_l = 1
c_r = 0
kr = 1.2 #per second

# mew = volumetric flow / cross sectional area
diam = 0.04 # meter
flow = 6.3e-4 #m^3/s
mew = flow / (np.pi*(diam**2)/4)

def reaction(c):
    return -kr*c

x = np.linspace(0,x_end,nx +1)
c = np.zeros(nx+1)
c[0] = c_l
c[nx] = c_r
#t = np.linspace(0,tend,nt+1)
fo = d*dt/dx**2
t = 0

for n in range (nt):
    t += dt
    c_old = np.copy(c)#do not store the solution for every time step
    c[0] = c_l
    rxn = reaction(c_old)
    for i in range (1,nx):
        if i*dx >= 0.1 and i*dx <= 0.9:
            c[i] = fo*c_old[i-1] + (1-2*fo)*(c_old[i]) + fo*c_old[i+1] - mew*dt*(c_old[i] - c_old[i-1])/dx + rxn[i]*dt
        else:
            c[i] = fo*c_old[i-1] + (1-2*fo)*(c_old[i]) + fo*c_old[i+1] - mew*dt*(c_old[i] - c_old[i-1])/dx
    c[nx]= c[nx -1]

# c is the y values
# x vlaues
x_val = np.linspace(0,1,100)
c_sum = simpson(x_val,c)
#sum in moles = concentration sum * volume
sum = c_sum*x_end*np.pi*(diam**2)/4
print(f'{sum} moles is lost during flushing')




















