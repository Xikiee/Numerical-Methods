import numpy as np
import sympy as sp
import time
import math
from scipy.linalg import lu
from numpy.linalg import norm
import pandas as pd
import matplotlib.pyplot as plt
import timeit
from scipy.interpolate import make_interp_spline




######################################### Step 1 #########################################
# assumption 1: Concentration of lake is constant. (PCB in = PCB out)
# assumption 2: Lake ideally mixed. (PCB concentration out = PCB conecntration in lake)
# assumption 3: PCB in for lake superior is 180 kg/yr


#Source PCB
pcb_s = 180
pcb_m = 810
pcb_h = 630
pcb_e = 2750
pcb_o = 3820


#Flow rate leaving
q_s = 72
q_m = 38
q_h = 160
q_e = 185
q_o = 215


# equation un arranged


# pcb_s = q_s*c_s
# pcb_m = q_m*c_m
# q_s*c_s + q_m* c_m + pcb_h = q_h*c_h
# q_h*c_h + pcb_e = q _e*c_e
# q_e*c_e + pcb_o = q_o*c_o




# equation rearranged


#     c_s                                          = pcb_s/q_s
#                c_m                               = pcb_m/q_m
# q_s*c_s + q_m* c_m - q_h*c_h                     = -pcb_h
#                      q_h*c_h - q_e*c_e           = -pcb_e
#                                q_e*c_e - q_o*c_o = -pcb_o






######################################### Step 2 #########################################


# matrix with Concentration of lake Ontario, Concentration of lake Erie, Concentration of lake Huron, Concentration of lake Michigan, Concentration of lake Superior


conc_m = np.array([[-q_o,q_e,0,0,0], [0,-q_e,q_h,0,0], [0,0,-q_h,q_m,q_s], [0,0,0,1,0], [0,0,0,0,1]])
solv_vec = np.array([-pcb_o,-pcb_e,-pcb_h,pcb_m/q_m,pcb_s/q_s]) # right vector



print(f'The matrix is {conc_m}')
print(f'The right Vector is {solv_vec}')
print(f'The solution vector is {np.linalg.solve(conc_m,solv_vec)}')


############## linalg solver: ##############
linalg = lambda: np.linalg.solve(conc_m,solv_vec)
time_linalg = timeit.timeit(linalg, number = 1)
linalg_v = np.linalg.solve(conc_m,solv_vec) #for the table




############## Gaussian elimination: ##############
def backsub(A,b):
   x = np.empty_like(b)
   N = len(b)
   for row in range(N)[::-1]:
       x[row] = (b[row] - np.sum(A[row, row +1:] * x[row+1:])) / A[row, row]
   return x
def gaussian_eliminate(A,b):
   A = np.array(A,dtype=np.float64)
   b = np.array(b,dtype=np.float64)
   assert A.shape[0] == A.shape[1], "Coefficient matrix should be square"
   N = len(b)
   for col in range(N-1):
       for row in range(col+1,N):
           d = A[row,col] / A[col,col]
           A[row,:] = A[row,:] - d * A[col,:]
           b[row] = b[row] - d * b[col]
   gauss_elim = backsub (A,b)
   return gauss_elim


gauss_elim= lambda: gaussian_eliminate(conc_m,solv_vec)
time_gauss = timeit.timeit(gauss_elim, number = 1)
gauss_elim_v = gaussian_eliminate(conc_m,solv_vec) #for the table


############## LU decomposition: ##############
#deffinition for forward sub
def forwardsub(L,d):
   N = len(L)
   y = np.empty_like(d)
   for row in range(N):
       y[row] = (d[row] - np.sum(L[row,:row] * y[:row])) / L[row,row]
   return y


#Deffinition for LU decompasition
def lu_decomp(A,b):
   P, L, U = lu(A)
   # Get L, U and P
   d = P @ b
   y = forwardsub(L, d)
   x = backsub(U, y)
   return x


lu_d = lambda: lu_decomp(conc_m, solv_vec)
time_lu = timeit.timeit(lu_d, number = 1)
lu_d_v = lu_decomp(conc_m, solv_vec) #for the table




############## Jacobi and Gauss-Seidel: ##############
# Define the jacobi function
def jacobi(A, b, tol=1e-2):
 
   # Set initial guess
   x = b + 1e-16
     
   # Initialize variables
   x_diff = 1
   N = A.shape[0]
   it_jac = 1
 
   # While not converged or max_it not reached
   while (x_diff > tol and it_jac < 1000):
       x_old = x.copy()
       for i in range(N):
           s = 0
           j_indices = np.concatenate((np.arange(0,i), np.arange(i+1, N)))
           s += A[i, j_indices] @ x_old[j_indices]
           # Compute new x value
           x[i] = (b[i] - s) / A[i,i]
         
       # Increase number of iterations
       it_jac += 1
       x_diff = norm(A@x - b)/norm(b)
     
   acc_jac = 100 - (100 * np.linalg.norm(A @ x - b) / np.linalg.norm(b))
 
 
   return x, acc_jac, it_jac


jacobi_solv = lambda: jacobi(conc_m, solv_vec)[0]
acc_jac, jacobi_itter = jacobi(conc_m, solv_vec)[1], jacobi(conc_m, solv_vec)[2]
time_jac = timeit.timeit(jacobi_solv, number = 1)
jacobi_solv_v = jacobi(conc_m, solv_vec)[0] #for the table


############## Gauss-Seidel: ##############
def guasseidel(A,b,tol= 1e-2):
   #set initial guess
   x = b + 1e-16
   #initialize variables
   x_diff = 1
   N = A.shape[0]
   it_seidel = 1




    #while not converged or max_it notreached
   while (x_diff > tol and it_seidel < 1000):
      x_old = x.copy()
      for i in range(N):
         s = 0
         s2 = 0
         j_indices_new = np.arange(0,i)
         j_indices_old = np.arange(i+1, N)
         s += A[i,j_indices_new] @ x[j_indices_new]
         s2 += A[i,j_indices_old] @ x_old[j_indices_old]




         # Compute new x value
         x[i] = (b[i] - s - s2) / A[i,i]




      #Increase number of iterations
      it_seidel += 1
      x_diff = np.linalg.norm(A@x - b)/np.linalg.norm(b)
   
   acc_seidel = 100 - (100 * np.linalg.norm(A @ x - b) / np.linalg.norm(b))
   return x, acc_seidel, it_seidel


seidel_solv = lambda: guasseidel(conc_m, solv_vec)[0]
acc_seidel, seidel_itter = guasseidel(conc_m, solv_vec)[1], guasseidel(conc_m, solv_vec)[2]
time_seidel = timeit.timeit(seidel_solv, number = 1)
seidel_solv_v = guasseidel(conc_m, solv_vec)[0] # for the table


#Creating a function to make dataframes into tables
#definition function to make dataframes into a pop up table
def make_into_table(data_frame, title):
   fig, ax = plt.subplots(figsize=(12, 6))
   fig.patch.set_visible(False)
   ax.axis('off')
   ax.axis('tight')
   table = ax.table(cellText=data_frame.values, rowLabels=data_frame.index, colLabels=data_frame.columns,loc='center',  cellLoc='center')
   #setting font size
   table.auto_set_font_size(False)
   table.set_fontsize(8)
   for (i, j), cell in table.get_celld().items():
        if i == 0 or j == -1:  # Checking for column labels (row 0) and row labels (column -1)
            cell.get_text().set_fontweight('bold')
   ax.set_title(title, fontweight = 'bold')
   
   fig.tight_layout()
   plt.show()


#Compiling a table for the solution vectors from each method
method = ['Linalg Solver', 'Gauss Elimination', 'LU Decompositio', 'Jacobi', 'Gauss Seidel']
type_tab = {'Linalg Solver' : linalg_v.tolist(), 'Gauss Elimination' : gauss_elim_v.tolist(),
            'LU Decompositio' : lu_d_v.tolist(), 'Jacobi' : jacobi_solv_v.tolist(), 'Gauss Seidel' : seidel_solv_v.tolist()}
rows = ['Row 1', 'Row 2', 'Row 3', 'Row 4', 'Row 5']


diff_sol = pd.DataFrame(type_tab, columns = method, index = rows)
make_into_table(diff_sol, 'Solution Vectors From Different Methods')




#Compiling a table with the most relevant outcomes
timings = [time_linalg, time_gauss, time_lu, time_jac, time_seidel]
accuracy = ['nan', 'nan', 'nan', acc_jac, acc_seidel]
iterations = ['nan', 'nan', 'nan', jacobi_itter, seidel_itter]


method_d = {'Method': method, 'Timings': timings, 'Accuracy': accuracy, 'Number of Iterations': iterations }
df_method = pd.DataFrame(method_d)
make_into_table(df_method, 'Different Matrix Solver Methods')




print(f'{acc_jac:.14f}') #True accuracy is this, however this value goes to the 10^-13 as to 100
#in this case the methods all produce the same solution vector, thus the accuracy is all the same.
# The difference is in the time it takes to solve.




######################################### Step 3 #########################################


#r =k1Cx


k_1 =  0.00584 #yr^-1
# assume steady state: pcb in - reaction * volume = pcb out # note equation is minus reaction as PCB is broken down


# equation un arranged
# pcb_s = q_s*c_s + k_1*v_s*c_s
# pcb_m = q_m*c_m + k_1*v_m*c_m
# q_s*c_s + + q_m* c_m  + pcb_h = q_h*c_h + k_1*v_h*c_h
# q_h*c_h  + pcb_e = q_e*c_e + k_1*v_e*c_e
# q_e*c_e  + pcb_o = q_o*c_o + k_1*v_o*c_o


# equation rearranged ######NOT FINISHED
#     c_s                                          = pcb_s/(q_s+ k_1*v_s)
#                c_m                               = pcb_m/(q_m+ k_1*v_m*)
# (q_s)*c_s + (q_m) c_m - (q_h+k_1*v_h)*c_h                     = -pcb_h
#                      (q_h)*c_h - (q_e+k_1*v_e)*c_e           = -pcb_e
#                                q_e*c_e - q_o*c_o = -pcb_o




v_s = 12000
v_m = 4900
v_h = 3500
v_e = 480
v_o = 1640


#adding this reaction to the matrix
r_conc_m = np.array([[-(q_o+(k_1*v_o)),q_e,0,0,0], [0,-(q_e+(k_1*v_e)),q_h,0,0], [0,0,-(q_h+(k_1*v_h)),q_m,q_s], [0,0,0,1,0], [0,0,0,0,1]])
r_solv_vec = np.array([-pcb_o,-pcb_e,-pcb_h,pcb_m/(q_m+(k_1*v_m)),pcb_s/(q_s+(k_1*v_s))]) # solution vector


#resolving the matrix
r_sol = np.linalg.solve(r_conc_m,r_solv_vec)
print(r_sol)




######################################### Step 4 #########################################
# pcb_m = q_m*c_m + q_b*c_m + k_1*v_m*c_m
# q_b*c_m + k_1*v_m*c_m + q_e*c_e + k_1*v_e*c_e + pcb_o = q_o*c_o + k_1*v_o*c_o




# equation rearranged
#     c_m                                          = pcb_m/(q_m+ *k_1*v_m + q_b)
# (q_b + k_1*v_m)*c_m + (q_e + k_1*v_e)*c_e - (q_o + k_1*v_o)*c_o =-pcb_o


# making a copy of the matrix in step 3 for the bypass matrix
b_conc_m = r_conc_m.copy()  
b_solv_vec = r_solv_vec.copy()


#creating an empty list to store the concentration values as bypass flow increases
lake_m = []
lake_o = []
lake_s = []
lake_e = []
lake_h = []


# calculating the concentrations of each lake as bypass flow increases
bypass_flow = [*range(101)]
for q_b in range (101):
   b_conc_m[0,3] = (q_b)
   b_solv_vec[3] = pcb_m/(q_m+ k_1*v_m + q_b)
   b_sol = np.linalg.solve(b_conc_m,b_solv_vec)
   lake_m.append(b_sol[3])
   lake_o.append(b_sol[0])
   lake_e.append(b_sol[1])
   lake_h.append(b_sol[2])
   lake_s.append(b_sol[4])




# creating the set up for the plot
lakes = (lake_m, lake_o, lake_h, lake_e)
lake_name = ['Lake Michigan', 'Lake Ontario', 'Lake Huron', 'Lake Erie']


# plotting the graph, creating for loop to make the subplots under 1 code
def plot_lakes(lake):
   fig_lake, ax = plt.subplots(2,2, figsize = (10,8), sharex = True)
   ax = ax.flatten()
   ax_num = 0
   for i in lake:
       ax[ax_num].plot(bypass_flow, i)
       ax[ax_num].set_xlabel('Bypass Flow Rate [km^3/yr]')
       ax[ax_num].set_ylabel('PCB Concentration [kg/km^3]')
       ax[ax_num].set_title(lake_name[ax_num])
       ax_num += 1
   fig_lake.suptitle('Concentration of Lakes as Bypass Flow Increases', fontweight = 'bold')


plot_lakes(lakes)
plt.show()




######################################### Step 5 #########################################
#the following tanks are refering to the bypass lanes
n_tanks = 1000 #number of tanks
v_r = 10**-9 #m^3 volume inside each tank
k_2 = 2*10**7
q_b = 20 #km^3/yr Q_bypass value assumption made from disscusion post




#Making PFR in series
def bypass(n):
   b_b_solv = np.zeros((n, 1))
   b_b_solv[0] = -(q_b - k_2*v_r) #multplied by cm, but in matrix
   bypass_matrix = np.zeros((n, n))  # the two brackets make it a 2d array with n by n
   for i in range(n):
       if i < 1:
           bypass_matrix[i, i] = -q_b
       else:
           bypass_matrix[i, i-1] = q_b - k_2 * v_r
           bypass_matrix[i, i] = -q_b  
   b_ans = np.linalg.solve(bypass_matrix, b_b_solv)
   return b_ans




#Adding the PFR in series to the existing concentration matrix
#making copies of the solution and initial matrix
pfr_conc_m = r_conc_m.copy()
pfr_solv_vec = r_solv_vec.copy()




#adjusting for the addition of the pfr bypass and solving
pfr_conc_m[0,3] = (bypass(n_tanks)[-1])
pfr_solv_vec[3] = pcb_m/(q_m+ k_1*v_m + q_b)
pfr_conc_solv = np.linalg.solve(pfr_conc_m, pfr_solv_vec)




#creating a definition function for plotting where n is the number of data sets being ploted
def plot_fig(n, data_x, data_y, x_name, y_name, title):
   if n>1:
       for i in range(n):
           plt.plot(data_x[i], data_y[i])


   else:
       plt.plot(data_x, data_y)
   plt.xlabel(f'{x_name}')
   plt.ylabel(f'{y_name}')
   plt.title(f'{title}', fontweight = 'bold')
   plt.show()




tank = [*range(1, n_tanks+1)]
plot_fig(1, tank, bypass(1000)*pfr_conc_solv[3], 'Tank Number', 'Concentration [kg/km^3]', 'PCB Concentration per Tank')


#Making a table to show effect
#creating a solution vector for a bypass flow of 20 without the pfr simulation


b_conc_m[0,3] = (q_b)
b_solv_vec[3] = pcb_m/(q_m+ k_1*v_m + q_b)
b_sol_20 = np.linalg.solve(b_conc_m,b_solv_vec)


#making a table with all the different concentrations
index_tab = ['No Degrade', 'Degrade', 'Bypass', 'PFR']
type_tab = [linalg_v.tolist(), r_sol.tolist(), b_sol_20.tolist(), pfr_conc_solv.tolist()]
columns_tab = ['Concentration in Lake Ontario', 'Concentraion in Lake Erie', 'Concentration in Lake Huron',
                'Concentration in Lake Michigan', 'Concentration in Lake Superior']


bypass_tab = pd.DataFrame(type_tab, columns = columns_tab, index = index_tab)
make_into_table(bypass_tab, 'Effects of Degradation Models on Lake Concentration')


######################################### Step 6 #########################################




#definition of the function
def func_t(t):
   func_t = -0.1 * t**3 + 0.58 * t**2 * math.cosh(-1/(t+1)) + math.exp(t/2.7) +9.6
   return func_t


t_values = np.linspace(0, 13, 1000)

# Calculate corresponding v(t) values
v_values = [func_t(t) for t in t_values]


# Plot the function
plt.plot(t_values, v_values, label='v(t)')
plt.title('Plot of v(t)')
plt.xlabel('t')
plt.ylabel('v(t)')
plt.legend()
plt.grid(True)
plt.show()
#definition of delta_x for riemann function
def delta_x(a, b, n):
   d_x = (b-a)/n
   return d_x


#function definitions
#riemann mid
def riemann_mid(func, n, a, b):
   sum = 0
   d_x = delta_x(a,b,n)
   for i in range(0, n):
       sum += d_x * (func(a+ (i*d_x) + (d_x/2)))
   return sum
riem_mid_val =riemann_mid(func_t, 20, 0, 12)


#riemann right
def riemann_right(func, n, a, b):
   sum = 0
   d_x = delta_x(a,b,n)
   for i in range(1, n+1):
        sum += d_x * (func(a + (i*d_x)))
   return sum
riem_right_val = riemann_right(func_t, 20, 0, 12)

#riemann left
def riemann_left(func, n, a, b):
   sum = 0
   d_x = delta_x(a,b,n)
   for i in range(0, n):
       sum += d_x * (func(a + (i*d_x)))
   return sum
riem_left_val = riemann_left(func_t, 20, 0, 12)

#trapazoid rule
def trapazoid(func, n, a, b):
   sum = 0
   d_x = delta_x(a,b,n)
   for i in range(0,n-1):
        sum += 0.5 * d_x * (func(a+i*d_x) + func(a+((i+1)*d_x)))
   return sum
trap_val = trapazoid(func_t, 20, 0, 12)

#Simpson rule
def simpson(func, n, a, b):
   d_x = delta_x(a,b,n)
   first = 0
   second = 0
   for i in range(1, n):
       if i % 3 != 0:
           first += func(a+i*d_x)
       else:
           second += func(a+i*d_x)
   sum = 3/8 * d_x * (func(a) + 3*first + 2*second + func(b))
   return sum
simpson_val = simpson(func_t, 20, 0, 12)

#making the data frame
data = [riem_mid_val, riem_right_val, riem_left_val, trap_val, simpson_val]

method_int = [['Riemenn Sum Middle', riem_mid_val], ['Riemenn Sum Left', riem_left_val],
              ['Riemenn Sum Right', riem_right_val], ['Trapezoidal', trap_val], ['Simpsons 3/8 Rule', simpson_val]]
df_int  = pd.DataFrame(method_int,  columns = ['Techniques', 'PCB S in'])

#plotting the data
make_into_table(df_int, "Integration Methods")

######################################### Step 7 #########################################


#made an assumption that the max is contained in the interval *i/1000, or is atleast close to that value


def monte(func, a, b, N):
   #finding the maximum of the function
   inter = 1000
   func_y=[]
   for i in range (a,(b*inter)+1):
      func_y.append(func(i/inter))
   y_0 = max(func_y)


   #making the monte integral
      # make the random x and y coordinates of the points
   x_coord = np.random.uniform(a,b,N)
   y_coord = np.random.uniform(0,y_0, N)
   n_0 = 0
   for i in range (N):
     if y_coord[i] <= func(x_coord[i]):
         n_0 +=1
   monte_ans = (n_0/N)*(y_0*(b-a))
   return monte_ans


#Adding different values of N to the table
j = 0
intervals = [10,50,100,1000,10000,100000]
for i in intervals:
    monte_ans = monte(func_t, 0, 12, i)
    df_int.loc[5+j] = [f'N at:{i}', monte_ans]
    j += 1




make_into_table(df_int, "Integration Methods with Monte (N)")
# points generated random, gives differing values each time code ran
# The integration is off when N is very small. As N increases, the integration becomes more consistent + accurate
######################################### Step 8 #########################################

# tank = [*range(1, n_tanks+1)]
x_dis = list ( range (1 ,12 ,2) )
y_dis = [13.40 ,15.00 ,22.0 ,16.70 ,10.60 ,8.30]

#Lagrange Interpolation
def lagrange(list1, list2,x):
   sum = 0
   numb = len(list1)
   for k in range (numb):
      prod = 1
      for n in range(numb):
         if n != k:
            prod *= (x-list1[n])/(list1[k]-list1[n])
      sum += list2[k]*prod
     
   return sum


#creating x_values
x_data = np.linspace(0,12,1000)
#calling the definition function
y_data = lagrange (x_dis, y_dis,x_data)

#### alternative code to show the equation with x symbols instead of a functioning function.
# def lagrange(list1, list2):
#    sum = 0
#    numb = len(list1)
#    x = sp.symbols('x')
#    for k in range (numb):
#       prod = 1
#       for n in range(numb):
#          if n != k:
#             prod *= (x-list1[n])/(list1[k]-list1[n])
#       sum += list2[k]*prod
     
#    return sum


# lagrange(x_dis,y_dis)


######################################### Step 9 #########################################

# interpolate the data also with a spline interpolation and plot the data, Lagrange itnerploant and spline interpolant in a single graph.
# Quantify the differences.

xc = np.linspace(0, 12, 1000)
ifun = make_interp_spline(x_dis, y_dis)
yc = ifun(xc)

#### quantify difference: ####
   #integrating lagrange function
lag_y_0 = max(y_data)

#making the monte integral
   # make the random x and y coordinates of the points
x_coord = np.random.uniform(0,12,100000)
y_coord = np.random.uniform(0,lag_y_0, 100000)
n_0 = 0
for i in range (100000):
   if y_coord[i] <= lagrange (x_dis, y_dis,x_coord[i]):
      n_0 +=1
lag_int = (n_0/100000)*(lag_y_0*(12-0))


sum_dif = lag_int - monte(ifun, 0, 12, 100000)
print(f"The difference between the Lagrange and Spline Interpolation is {sum_dif} in area")


# this difference can also be seen on the figure
y_diff = y_data - yc
plt.plot(x_data,y_data, label = 'Lagrange Function')
plt.plot(xc, yc, label = 'Spline Interpolate')
plt.plot(x_data,y_diff, label = 'Difference')
plt.plot(x_data,np.zeros(len(x_data)), color = 'k', linestyle = "-")
plt.title ('Lagrange Interpolate vs Spline Interpolate', fontweight = 'bold')
plt.xlabel('Months')
plt.ylabel('Discharge Amounts')
plt.legend()
plt.grid()
plt.show()


######################################### Step 10 #########################################


new_pcb_s = 160


new_solv_vec = pfr_solv_vec.copy()
new_solv_vec[4] = new_pcb_s/(q_s+(k_1*v_s))
new_inlet_solv = np.linalg.solve(pfr_conc_m, new_solv_vec)
diff = pfr_conc_solv - new_inlet_solv


index_tab = ['PCB Assumption', 'PCB Integration', 'Difference']
type_tab = [pfr_conc_solv.tolist(), new_inlet_solv.tolist(), diff.tolist(), ]
columns_tab = ['Concentration in Lake Ontario', 'Concentraion in Lake Erie', 'Concentration in Lake Huron',
                'Concentration in Lake Michigan', 'Concentration in Lake Superior']


pcb_s_effect = pd.DataFrame(type_tab, columns = columns_tab, index = index_tab)
make_into_table(pcb_s_effect, 'Sensitivity of the Lake and Bypass System Towards the Inlet Concentration,')








def RK2_mid(f, t_span, c0, n=100):
    dt = (t_span[1]-t_span[0])/n
    t = np.linspace(t_span[0], t_span[1], n+1)
    c = np.zeros(n+1)
    c[0] = c0
    for i in range(n):
        k1 = f(t[i],c[i])
        k2 = f(t[i]+(1/2*dt),c[i] + (1/2*dt*k1))
        c[i+1] = c[i] + dt*k2
#        print(f't: {t:1.2f}, c: {c:1.2f}')
    return t,c
t2,c2 = RK2_mid(lambda t, c: -1*c,[0,2], 1,20)
print(np.vstack([t,c]).T)
plt.plot(t2,c2,marker = '.', label = 'RK2_mid')
#plt.plot(t1,c1,marker = '.', label = 'RK2')
plt.plot(t,c,marker = '.', label = 'Euler')
plt.legend()
plt.show()


def func(t,c):
   k1 = 10
   k2 = 1
   r1 = k1*c[0]
   r2 = k2*c[0]
   f = np.zeros_like(c)
   f[0] = -r1
   f[1] = r1 - r2
   f[2] = r2
   return f


def euler_eplc_systems(func, t_span, c_0, n=100): #n is the number of steps
   dt = (t_span[1] - t_span[0])/n
   t = np.linspace(t_span[0], t_span[1], n+1) #new addition
   c_0 = np.asarray(c_0, dtype= float) #converge a list into an array
   c = np.zeros((n+1, c_0.size)) #should be an array of arrays
   c[0] = c_0 #this is now a vector
   print(f"t: {t[0]:f}, c: {np.array2string(c[0])}")
   for i in range(n): #counting of the steps
       k1 = func(t[i], c[i])  #k1 is an array of 3 elements
       c[i+1] = c[i] + dt*k1   #updating the the array and it s already a vector
       print(f"t: {t[i]:f}, c: {np.array2string(c[i+1])}")
       #print(f't: {t:1.2f}, c: {c:.6f}')
   return t, c


np.set_printoptions(precision = 8, floatmode = 'fixed', suppres = True)
t_e_syst, c_e_syst = euler_eplc_systems(func, [0,2], [1,0,0], 100)

