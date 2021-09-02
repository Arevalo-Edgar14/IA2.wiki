
## Weights explicit update
```
self.w = self.w + np.multiply((self.learning_rate * error), xi) 
```
***
## Error Calculation
```
# test method
def Pw(self, x):
    # x dot product weights
    xw = np.dot(x, self.w)
    return self.activation(xw)

def error(self, x, i):
    return self.y[i] - self.Pw(x)

def activation(self, xw):
    if xw >= 0:
        return 1
    return -1 if self.bipolar else 0

***
