import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sps

#part a
x_end = 1 # meter
nx = 100
nt = 1000
dx = x_end/nx
d = 1e-3
tend = 4
dt = tend/nt
c_l = 1
c_r = 0
kr = 1.2 #s^-1

# mew = vlumetric flow / cross sectional area
diam = 0.04 # meter
flow = 6.3e-4 #m^3s^-1
mew = flow / (np.pi* (diam**2/4))

def reaction(c):
    return -kr*c

x = np.linspace(0,x_end,nx +1)
c = np.zeros(nx+1)
c[0] = c_l
c[nx] = c_r
#t = np.linspace(0,tend,nt+1)
fo = d*dt/dx**2
t = 0


iplot = 0
plt.ion()
figure, ax = plt.subplots(figsize = (10,5))
line = []
line += ax.plot(x,c)
plt.title(f"Time = {t:5.3f} s")
plt.xlabel("Axial position")
plt.ylabel("concentration")
plt.xlim(0,x_end)
plt.ylim(0,max(c_l,c_r))
plt.grid()


for n in range (nt):
    t += dt
    c_old = np.copy(c)#do not store the solution for every time step
    c[0] = c_l
    rxn = reaction(c_old)
    for i in range (1,nx):
        if dx*i >= 0.1 and dx*i <= 0.9:
            c[i] = fo*c_old[i-1] + (1-2*fo)*(c_old[i]) + fo*c_old[i+1] -mew*c_old[i]*dt/dx + mew*c_old[i-1]*dt/dx + rxn[i]*dt
        else: 
            c[i] = fo*c_old[i-1] + (1-2*fo)*(c_old[i]) + fo*c_old[i+1] -mew*c_old[i]*dt/dx + mew*c_old[i-1]*dt/dx
    c[nx]= c[nx -1]

    iplot +=1
    if (iplot % 10 == 0): #plotting every 10th timestep
        plt.title(f"Time = {t:5.3f} s")
        line[0].set_ydata(c)
        figure.canvas.draw()
        figure.canvas.flush_events()
        iplot = 0
    

plt.pause(30)
plt.show()




########### part b
# repeting for 200 time steps

nt_2 = 200
dt_2 = tend/nt_2

c_2 = np.zeros(nx+1)
c_2[0] = c_l
c_2[nx] = c_r
#t = np.linspace(0,tend,nt+1)
fo_2 = d*dt_2/dx**2
t = 0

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

for n in range (nt_2):
    t += dt_2
    c_old = np.copy(c_2)#do not store the solution for every time step
    c[0] = c_l
    rxn = reaction(c_old)
    for i in range (1,nx):
        if dx*i >= 0.1 and dx*i <= 0.9:
            c_2[i] = fo*c_old[i-1] + (1-2*fo)*(c_old[i]) + fo*c_old[i+1] -mew*c_old[i]*dt_2/dx + mew*c_old[i-1]*dt_2/dx + rxn[i]*dt_2
        else: 
            c_2[i] = fo*c_old[i-1] + (1-2*fo)*(c_old[i]) + fo*c_old[i+1] -mew*c_old[i]*dt_2/dx + mew*c_old[i-1]*dt_2/dx
    c[nx]= c[nx -1]

    iplot +=1
    if (iplot % 10 == 0): #plotting every 10th timestep
        plt.title(f"Time = {t:5.3f} s")
        line[0].set_ydata(c)
        figure.canvas.draw()
        figure.canvas.flush_events()
        iplot = 0

plt.pause(30)
plt.show()

# the lower number of steps result in the graph not plotting correctly

###########  part c
### What happens if you use a central differencing scheme for the convective term, using 100 grd points and 1000 times steps?


c_3 = np.zeros(nx+1)
c_3[0] = c_l
c_3[nx] = c_r
t = 0

iplot = 0
plt.ion()
figure, ax = plt.subplots(figsize = (10,5))
line = []
line += ax.plot(x,c)
plt.title(f"Time = {t:5.3f} s")
plt.xlabel("Axial position")
plt.ylabel("concentration")
plt.xlim(0,x_end)
plt.ylim(0,max(c_l,c_r))
plt.grid()


for n in range (nt):
    t += dt
    c_old = np.copy(c_3)#do not store the solution for every time step
    c_3[0] = c_l
    rxn = reaction(c_old)
    for i in range (1,nx):
        if dx*i >= 0.1 and dx*i <= 0.9:
            c_3[i] = fo*c_old[i-1] + (1-2*fo)*(c_old[i]) + fo*c_old[i+1] -mew*c_old[i-1]*dt/dx + mew*c_old[i+1]*dt/dx + rxn[i]*dt
        else:
            c_3[i] = fo*c_old[i-1] + (1-2*fo)*(c_old[i]) + fo*c_old[i+1] -mew*c_old[i-1]*dt/dx + mew*c_old[i+1]*dt/dx + rxn[i]*dt
    c[nx]= c[nx - 1]

    iplot +=1
    if (iplot % 10 == 0): #plotting every 10th timestep
        plt.title(f"Time = {t:5.3f} s")
        line[0].set_ydata(c)
        figure.canvas.draw()
        figure.canvas.flush_events()
        iplot = 0
    

plt.pause(30)
plt.show()


