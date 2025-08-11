from PIL import Image
import numpy as np
from tensorflow.keras.datasets import mnist
###only importing tensor flow to get the DATASET ONLY,This prevents me from installing the MNIST dataset on everydevice i use(which is time consuming)



##THIS WAS PART OF MY OTHER PROJECT CALLED STOCKANALYSIS TOOL SO IF YOU WOULD LIKE TO SEE THE ADVANCEMENTS OF THE CODE WITH TIME PLEASE SWTICH TO THAT AND CHECK THE HISTORY OF THE "check stock.py file"
##extremely for any inconvenience
(x_train, y_train), (x_test, y_test) = mnist.load_data()


print(x_train)




#this code was hardcoded with relu function and will need to change the backward propogation fucntion if it is changed as it is


#implimeted with sgd




#to add for next:
#currently the kernal is too large see the error
#explore gradient clipping as seems as though dl/da is growing exponentionally large at the end
#could impliment a way to prevent vanishing gradient problem however it isnt an issue






#current assumption is that all images are black and white so can take single values from RGB as black to white share same RGB can change this easily later
class layer0 :
    def forward_propogation(self,image_path,image_set = None):
        if image_set != None:
            self.output = image_set
        else:
            self.output =  self.image_to_pixel_val(image_path)
        self.image_width , self.image_height = self.image_MetaData(image_path)
    def image_MetaData(self,image_path):
        image = Image.open(image_path)
        image_width = image.width
        image_height = image.height
        return image_width , image_height


    def image_to_pixel_val(self,image_path):
        image = Image.open(image_path).convert('L')
        image = np.asarray(image)
        return image








class Convolutional_Layer():
    def __init__(self,prev_layer = None,dim = 3,bias = 0 , kernal = [[10,10,10],[10,10,10],[10,10,10]]):
        self.prev_layer = prev_layer
        #passing class layer0 wont be demanding as its pass by reference
        self.dim = dim
        self.kernal = kernal
        self.bias = bias
    def forward_propogation(self,prev_layer):
        self.prev_layer = prev_layer
        self.output = self.get_sample_from_image(self.prev_layer)
        self.image_width , self.image_height = self.image_metadata()


    def image_metadata(self):
        #for the next layers kernal restrictions
        try:
            width = len(self.output[0])
        except:
            raise Exception("there has been an issue with the output in layer 1,specifically with the output (caught in image_metadata method)")
        return int(width) , int(len(self.output))
   
    def get_sample_from_image(self,prev_layer):
        #lets say we do a 1 3x3 kernal(later we can create instances with random values as kernals)
        #implimentation will be top upper left will be the first and we will calculate from that
        #careful of boundaries
        top_left = [0,0]
        min_sample = [] #allows for 2d array so can easily to a matrix multiplication
        sample = []
        try:
            x = prev_layer.image_height
        except:
            raise Exception(prev_layer)
        output = 0
        output_matrix = []
        #cross corrolation
        for y in range(top_left[0], prev_layer.image_height - self.dim + 1):  # y-direction (rows)
            output_row = []
            for x in range(top_left[1], prev_layer.image_width - self.dim + 1):  # x-direction (columns)
                sample = []
                for i in range(self.dim):
                    row = []
                    for j in range(self.dim):
                        row.append(float(prev_layer.output[y + i][x + j]))
                    sample.append(row)
                sample = np.array(sample)
                output = (np.sum(sample * self.kernal))
                output_row.append(output.tolist())
            output_matrix.append(output_row)
        #self.show_image_of_layer(output_matrix) #this just shows the output visually
        return np.array(output_matrix)
    def show_image_of_layer(self,output_matrix):
        #fun little method that will allow me to see the output image of each layer to see how and what the neural network is doing
        # Normalize output_matrix to 0–255
        output_array = np.array(output_matrix, dtype=np.float32)
        output_array = output_array - output_array.min()
        #self.Pixel_to_image(output_array)


    def Pixel_to_image(self,output_array):
        if output_array.max() > 0:
            output_array = output_array / output_array.max()
        output_array = (output_array * 255).astype(np.uint8)
        rgb_image = np.stack([output_array]*3, axis=-1)  # shape: (height, width, 3)


        # Create image and display
        img = Image.fromarray(rgb_image, mode='RGB')
        img.show()
    def RELU(self,input):
        return np.maximum(0,input)
    def backward_propogation(self,dL_da,learning_rate = 0.002):
        print(dL_da)
        #key - even though last layer will still need to return output as if i add 2/3 conv layers (which is common) it needs to be able to process it
        dL_dz = dL_da * (self.output > 0).astype(float)
        dL_dW = np.zeros_like(self.kernal, dtype=float)
        input_data = self.prev_layer.output
        for y in range(dL_dz.shape[0]):
            for x in range(dL_dz.shape[1]):
                sample = []
                for i in range(self.dim):
                    row = []
                    for j in range(self.dim):
                        row.append(int(input_data[y+i][x+j]))
                    sample.append(row)
                sample = np.array(sample)
                dL_dW += dL_dz[y, x] * sample


        #kernel update
        self.kernal -= learning_rate * dL_dW


        # dL/dI
        dL_dI = np.zeros_like(input_data, dtype=float)
        rot_kernel = np.rot90(self.kernal, 2)
        for y in range(dL_dI.shape[0] - self.dim + 1):
            for x in range(dL_dI.shape[1] - self.dim + 1):
                for i in range(self.dim):
                    for j in range(self.dim):
                        dL_dI[y+i, x+j] += dL_dz[y, x] * rot_kernel[i, j]
        print(self.kernal)
        return dL_dI


class MaxPooling2D:
    #this class will get the maximum value of a kernal
    def __init__(self):
        self.max_index = None
        self.dim = 3
        #self.Pixel_to_image()
    def forward_propogation(self,prev_layer):
        self.prev_layer = prev_layer
        self.output = self.MaxPooling(prev_layer)#implimented this way so that only next layers have access to prev layers
        self.image_height,self.image_width = self.image_MetaData(self.output)
    def image_MetaData(self,output_matrix):
        try:
            width = len(output_matrix[0])
        except:
            raise Exception("fatal error with width")
        return len(output_matrix), width
    def Pixel_to_image(self,output_array):
        if output_array.max() > 0:
            output_array = output_array / output_array.max()
        output_array = (output_array * 255).astype(np.uint8)


        # Convert grayscale to RGB by stacking
        rgb_image = np.stack([output_array]*3, axis=-1)  # shape: (height, width, 3)


        # Create image and display
        img = Image.fromarray(rgb_image, mode='RGB')
        img.show()
    def MaxPooling(self,input_layer):
        #issue with the pooling layer is that if the matrix is constant matrix it will just add it to the matrix and wont pool it (only the black and white image is pooled down )
        top_left = [0,0]
        max = -100 # pixel value cant be below 0 so by nature will always be overwritten
        output_matrix = []
        output_matrix_per_row = []
        output_index = []
        for y in range(top_left[0], input_layer.image_height - self.dim + 1):  # y-direction (rows)
            output_matrix_per_row = []
            for x in range(top_left[1], input_layer.image_width - self.dim + 1):  # x-direction (columns)
                max = -100
                for i in range(self.dim):
                    for j in range(self.dim):
                        if (max < int(input_layer.output[y+i][x+j])):
                            max = int(input_layer.output[y+i][x+j])
                            max_pos = (y + i, x + j)
                output_matrix_per_row.append(max)
                output_index.append(max_pos)
            output_matrix.append(output_matrix_per_row)
        self.max_index = output_index
        #print(np.array(output_matrix).size)
        return np.array(output_matrix)
    def backward_propogation(self,dL_dA):
        #print(dL_dA.size)
        input_height, input_width = self.prev_layer.image_height, self.prev_layer.image_width
        dL_dZ = np.zeros((input_height, input_width))  # same shape as input
        i = 0
        for x in self.max_index:
            dL_dZ[x[0], x[1]] = dL_dA.flat[i]
            i = i + 1
        #self.Pixel_to_image(dL_dZ)
        self.prev_layer.backward_propogation(self.gradient_clipping(dL_dZ))
    def gradient_clipping(self,gradients):
        #can clip by threshold but that can change the gradients trajectory
        #clipping by norm
        max_norm = 10 #if exceeds 10 dont normalise as normalising small values is use less as it just makes it smaller
        sum_sq = 0.0
        for i in range(len(gradients)):
            for j in range(len(gradients[1])):
                sum_sq += gradients[i][j] ** 2
        norm = sum_sq ** 0.5  # sqrt
        if norm > max_norm and norm != 0:
            scale = max_norm / norm
            for i in range(len(gradients)):
                for j in range(len(gradients[1])):
                    gradients[i] *= scale
       
        return gradients
       
   
   


class Flattern:
    #class will create a 1d array and also normalise ([0,1]) it so it can be easily processed in the dense layer
    def __init__(self):
        pass
    def forward_propogation(self,prev_layer):
        self.prev_layer = prev_layer
        output_1 = self.flattern(prev_layer)
        self.shape = prev_layer.image_height , prev_layer.image_width
        self.output,self.max,self.min = self.MinMaxFunction(output_1)
        #keeping track of the max and min if i need to reverse the minmax function (may b needed for back prop)


    def flattern(self,prev_layer):
        flattern_array = []
        for arr in prev_layer.output:
            for data in arr:
                flattern_array.append(int(data))
        return flattern_array
    def MinMaxFunction(self,input):
        normalised_output = []
        maximum = max(input)
        minimum = min(input)
        for x in input:
            normalised_output.append((x-minimum)/(maximum-minimum))
        return normalised_output,maximum,minimum
    def backward_propogation(self,dl_da):
        dl_dz = dl_da.reshape(self.shape)
        self.prev_layer.backward_propogation(dl_dz)
    def gradient_clipping(self,gradients):
        pass
class DenseLayer():
    class DenseLayer_neuron():
        def __init__(self,len_prev_layer,ActivationFunc_str = "RELU"):
            self.bias = 0
            self.weight = np.random.rand(len_prev_layer)
            self.ActivationFunc_str = ActivationFunc_str
            self.input = None
            self.output = None
        def forward_propogation(self,input):
            self.input_to_neuron = np.array(input, dtype=np.float64)
            self.output = self.ActivationFunc(np.dot(self.weight,input)+ self.bias)
            return self.output
        def ActivationFunc(self,y):
            #allows me to change to another activiation func if needed in future
            if (self.ActivationFunc_str  == "RELU"):
                return max(0,y)
            else:
                raise Exception("error with choosing activation funcn")
        def backward(self, dL_da, learning_rate = 0.002):
            # working backwards with dedrivative
            dL_dz = dL_da * (1 if self.output> 0 else 0)  #piece wise derivative (relu function)
            dL_dw = np.array((dL_dz), dtype=np.float64) * self.input_to_neuron
            dL_db = dL_dz
            #for next layer
            dL_dx = dL_dz * self.weight


            # Update weights and bias
            self.weight -= learning_rate * dL_dw
            self.bias -= learning_rate * dL_db
            return dL_dx    


    def __init__(self, neurons_amount=10):
        self.neurons_amount = neurons_amount
    def forward_propogation(self,prev_layer):
        self.prev_layer = prev_layer
        self.neurons = [self.DenseLayer_neuron(len(self.prev_layer.output)) for _ in range(self.neurons_amount)]
        self.output = [neuron.forward_propogation(self.prev_layer.output) for neuron in self.neurons]
    def backward_propogation(self, output_gradient, learning_rate=0.002):
        inp_gradient_tot = np.zeros_like(self.prev_layer.output, dtype=np.float64)#


        for neuron, dL_da in zip(self.neurons, output_gradient):
            dL_dx = neuron.backward(dL_da, learning_rate)
            inp_gradient_tot += dL_dx #pass to next layer
        self.prev_layer.backward_propogation(self.gradient_clipping(inp_gradient_tot))
    def gradient_clipping(self,gradients):
        #can clip by threshold but that can change the gradients trajectory
        #clipping by norm
        max_norm = 10 #if exceeds 10 dont normalise as normalising small values is use less as it just makes it smaller
        sum_sq = 0.0
        for i in range(len(gradients)):
            sum_sq += gradients[i] ** 2
        norm = sum_sq ** 0.5  # sqrt
        if norm > max_norm and norm != 0:
            scale = max_norm / norm
            for i in range(len(gradients)):
                gradients[i] *= scale
       
        return gradients
       
       






class Transpose_2d():
    #implimented as a class as if used in a class an instance would be created each time
    def __init__(self,data):
        self.output = self.Transpose_meth(data)


    def Transpose_meth(self, data):
        new_Transpose_list = []
        rows = len(data)
        cols = len(data[0])
        #cols = 0
       


        for j in range(cols):
            temp = []
            for i in range(rows):
                temp.append(float(data[i][j]))
            new_Transpose_list.append(temp)
        return new_Transpose_list










class finalLayer():
    def __init__(self):
        pass
    def forward_propogation(self,prev_layer,backward_prop = True):
        input = prev_layer.output
        self.output = self.Final_layer(input)
        if backward_prop == True:
            self.Error = self.backward_propogation()
            prev_layer.backward_propogation(self.Error)#the start of the "backward prop dominos effect"
    def Final_layer(self,input):
        total = 0
        ret_list = []
        for var in input:
            total += var
        for var in input:
            ret_list.append(float(var/total))
        return ret_list
    def backward_propogation(self,Actual_output = [0,0,0,0,0,0,1,0,0,0]):
        #ensure that actual output param is something like this [0,1,0,0,0,0,0,0,0,0] for now currently set it as 7 as its the test param
        #change actual output
        Error_list = []
        temp = 0
        if len(self.output) != len(Actual_output):
            raise Exception("we have a miss match between the predicted list and neural network list ")
        #needed as we are entering a loop that will have a precondition they will be equal in size
        for i in range(0,len(self.output)):
            temp = Actual_output[i] - self.output[i]
            Error_list.append(temp)
        return Error_list












input_layer = layer0()
layers = [
    Convolutional_Layer(prev_layer=input_layer, dim=3, bias=0),
    MaxPooling2D(),
    MaxPooling2D(),
    MaxPooling2D(),
    Flattern(),
    DenseLayer(neurons_amount=40),
    DenseLayer(neurons_amount=10),
    finalLayer()
]


def run_pipeline(image_path):
    input_layer.forward_propogation(image_path)
    prev_layer = input_layer
    for layer in layers:
        layer.forward_propogation(prev_layer)
        prev_layer = layer
    return prev_layer.output




output = run_pipeline(r'C:\Users\Azlan\OneDrive\Desktop\StockAnalysisTool\trianing_dat.jpg')



