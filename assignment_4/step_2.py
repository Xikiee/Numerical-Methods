import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sps
import scipy.sparse.linalg as spss

#implicit
####### Part A


x_end = 1 # meter
tend = 4
d = 1e-3
c_l = 1
c_r = 0
kr = 1.2 #per second

# mew = volumetric flow / cross sectional area
diam = 0.04 # meter
flow = 6.3e-4 #m^3/s
mew = flow / (np.pi*(diam**2)/4)

def implicit(nx, nt):
    dx = x_end/nx
    dt = tend/nt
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

    A = sps.diags([ - mew*dt/(dx), -1 - (-kr)*dt + mew*dt/dx],[0,1], shape = (nx+1,nx+1))
    A = sps.csr_matrix(A) #efficient to solve using ludecomp
    A[0,0] = 1
    A[0,1] = 0
    A[nx,nx] = 1
    A[nx,nx-1] = -1 #-1 for xero gradient # 0 for...
    for i in range(1, nx):
        if i*dx <0.1 or i*dx>0.9:
            A[i,i] = A[i,i] - kr*dt

    for n in range (nt):
        t += dt
        c_old = np.copy(c)#do not store the solution for every time step
    
        b = c_old
        b[nx]=0
        c = sps.linalg.spsolve(A,b)

        iplot +=1
        if (iplot % 10 == 0):
            plt.title(f"Time = {t:5.3f} s")
            line[0].set_ydata(c)
            figure.canvas.draw()
            figure.canvas.flush_events()
            iplot = 0

    plt.pause(40)
    plt.show()

implicit(10, 1000)


####### part B
#implement the diffusion term. 


def implicit_ft_diffusion(nx, nt):
    dx = x_end/nx
    dt = tend/nt
    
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

    A = sps.diags([-fo - mew*dt/dx, 1+2*fo + mew*dt/dx - (-kr)*dt,-fo],[-1,0,1], shape = (nx+1,nx+1))
    A = sps.csr_matrix(A) #efficient to solve using ludecomp
    A[0,0] = 1
    A[0,1] = 0
    A[nx,nx] = 1
    A[nx,nx-1] = -1 #-1 for xero gradient # 0 for...
    for i in range(1, nx):
        if i*dx <0.1 or i*dx>0.9:
            A[i,i] = A[i,i] - kr*dt

    for n in range (nt):
        t += dt
        c_old = np.copy(c)#do not store the solution for every time step
    
        b = c_old
        b[nx]=0
        c = sps.linalg.spsolve(A,b)


        iplot +=1
        if (iplot % 10 == 0):
            plt.title(f"Time = {t:5.3f} s")
            line[0].set_ydata(c)
            figure.canvas.draw()
            figure.canvas.flush_events()
            iplot = 0

    plt.pause(40)
    plt.show()

implicit_ft_diffusion(100, 1000)

######## part C

#what happens if you use 200 times steps
implicit_ft_diffusion(100, 200)
#nothing happens visual, I assume that the solutinos are more accurate as more points are calculated 