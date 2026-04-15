noise={1:0.15, 0:0.7, -1:0.15}

delta=list(noise.keys())

print(delta)

probs=[]

for d in delta:
    probs.append(noise[d])

print(probs)

import random
val=[]

for i in range(100):
    sample= random.choices(delta, weights=probs, k=1)
    val.append(sample[0])

print(val)
coutnt_0=0
coutnt_1=0
coutnt_1_=0

for i in range(len(val)):
    if val[i]==0:
        coutnt_0+=1
    elif val[i]==1:
        coutnt_1+=1
    elif val[i]==-1:
        coutnt_1_+=1
print(f"count of 0: {coutnt_0}")
print(f"count of 1: {coutnt_1}")
print(f"count of -1: {coutnt_1_}")

