import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sps
import scipy.sparse.linalg as spss
import scipy.integrate as sp

sp.solve_ivp

info(sp.solve_ivp)

flow_n = 11.2*(10**-4) #[m^3s^-1] flow of nitrogen, negative as flowing opposite to previous

# initialize the reactor to reach steady state
nx = 100
nt = 10000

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

x = np.linspace(0,x_end,nx +1)
c = np.zeros(nx+1)
c[0] = c_l
c[nx] = c_r

fo = d*dt/dx**2

A = sps.diags([-fo - mew*dt/dx, 1+2*fo + mew*dt/dx - (-kr)*dt,-fo],[-1,0,1], shape = (nx+1,nx+1))
A = sps.csr_matrix(A) #efficient to solve using ludecomp
A[0,0] = 1
A[0,1] = 0
A[nx,nx] = 1
A[nx,nx-1] = -1 #-1 for xero gradient # 0 for...

for i in range(1, nx):
    if i*dx < 0.1 or i*dx>0.9:
        A[i, i] = A[i,i] - kr*dt 

for n in range (nt):
    c_old = np.copy(c)#do not store the solution for every time step
    b = c_old
    b[nx]=0
    c = sps.linalg.spsolve(A,b)

#### Starting the Flush ###
def simpson(x, y):
    sum = 0
    dx = (x[1]-x[0])
    for i in range(len(x)):
        if i>0 and i<len(x)-1:
            sum += (dx/6) * (y[i-1]+4*y[i]+y[i+1])
    return sum

def flush(t_e,plot): #making it into a definition in order to take the concentration plot at arbitraty times
    c_2 = np.copy(c)
    outflow = [] # Total outflow of A at specific times
    t_x = np.linspace(0,x_end,nx)

    mew_2 = flow_n / (np.pi*(diam**2)/4)
    B = sps.diags([(fo), -(1+mew_2*dt/dx + 2*fo + kr*dt), (fo + mew_2*dt/dx)], [-1,0,1], shape = (nx+1, nx + 1))
    B = sps.csr_matrix(B) #efficient to solve using ludecomp
    B[nx,nx] = 1
    B[nx,nx-1] = 0 #-1 for xero gradient # 0 for...  
    for i in range(1, nx):
        if i*dx < 0.1 or i*dx>0.9:
            B[i, i] = B[i,i] + kr*dt

    t = 0
    if plot == 'plot':
        iplot = 0
        plt.ion()
        figure, ax = plt.subplots(figsize = (10,5))
        line = []
        line += ax.plot(x,c_2)
        plt.title(f"Time = {t:5.3f} s")
        plt.xlabel("Axial position")
        plt.ylabel("concentration")
        plt.xlim(0,x_end)
        plt.ylim(0,max(c_l,c_r))
        plt.grid()

    for n in range (int(t_e*nt/tend)):
        t += dt
        c_old = np.copy(c_2)#do not store the solution for every time step
        b = c_old
        b[nx]=0
        c_2 = sps.linalg.spsolve(B,b)
        outflow.append(np.abs(simpson(t_x, c_old)-simpson(t_x, c_2))) 


        if plot == 'plot':
            iplot +=1
            if (iplot % 10 == 0):
                plt.title(f"Concentration at Different Axial Position Flush, Grid points = {nx}, Time steps = {nt}, Time = {t:5.3f} s", fontweight = 'bold')
                line[0].set_ydata(c_2)
                figure.canvas.draw()
                figure.canvas.flush_events()
                iplot = 0
    if plot == 'plot':
        plt.pause(40)
        plt.show()
        plt.ioff()
    return c_2, outflow

flush(1.4, 'plot') #Ploting to check

###### Part B
c_00 = flush(0, 'noplot')[0]
c_01 = flush(0.2, 'noplot')[0]
c_02 = flush(0.5, 'noplot')[0]
c_03 = flush(0.8, 'noplot')[0]
c_04 = flush(1.3, 'noplot')[0]

plt.plot(x,c_00, label = 't = 0 s')
plt.plot(x,c_01, label = 't = 0.2 s')
plt.plot(x,c_02, label = 't = 0.5 s')
plt.plot(x,c_03, label = 't = 0.8 s')
plt.plot(x,c_04, label = 't = 1.3 s')
plt.title('Concentration at Differing Locations During Different After Flush', fontweight = 'bold')
plt.xlabel('Axial Position in Reactor [m]')
plt.ylabel('Concentration [mol/m^3]')
plt.xlim(0,x_end)
plt.ylim(0, max(c_l, c_r))
plt.legend()
plt.grid()
plt.show()

# After 1.4 seconds the concentration of A is negligebly small therefore the entire bed is 0 after 1.4 seconds

##### Part C
t_x = np.linspace(0,1.4,int(1.4*nt/tend))
outflow = flush(1.4, 'noplot')[1]
plt.plot(t_x, outflow)
plt.title("Outflow Concentration During Flushing", fontweight = 'bold')
plt.xlabel('Time [s]')
plt.ylabel('Concentration [mol/m^3]')
plt.grid()
plt.show()

##### Part D

print (f'{simpson(t_x, outflow)* np.pi * (diam**2)/4 * x_end} moles is lost during flushing with reaction')
print (f'0.0005894999795562995 moles is lost during flushing without reaction')
