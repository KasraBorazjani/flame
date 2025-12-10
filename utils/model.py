import tensorflow as tf
from tensorflow import keras
from keras.layers import Conv2D, BatchNormalization, Activation, MaxPooling2D, ReLU, Input, Add, Dense, Flatten, Dropout
from keras.models import Model


##########################
######### Model ##########
##########################

def normal_block(x, filters):
  #first CNN layer:
  res = Conv2D(filters=filters, kernel_size=(1, 1), strides=(1, 1), padding='same')(x)
  #second CNN layer:
  res = Conv2D(filters=filters, kernel_size=(3, 2), strides=(1, 1), padding='same')(res)
  res = BatchNormalization()(res)
  res = ReLU()(res)
  #third CNN layer:
  res = Conv2D(filters=filters, kernel_size=(3, 2), strides=(1, 1), padding='same')(res)
  res = BatchNormalization()(res)


  return res



def residual_block(x, filters):
  #first CNN layer:
  res = Conv2D(filters=filters, kernel_size=(1, 1), strides=(1, 1), padding='same')(x)
  #second CNN layer:
  res = Conv2D(filters=filters, kernel_size=(3, 2), strides=(1, 1), padding='same')(res)
  res = BatchNormalization()(res)
  res = ReLU()(res)
  #third CNN layer:
  res = Conv2D(filters=filters, kernel_size=(3, 2), strides=(1, 1), padding='same')(res)
  res = BatchNormalization()(res)

  shortcut = x
  if x.shape[-1] != filters:
    shortcut = Conv2D(filters=filters, kernel_size=(1, 1), strides=(1, 1), padding='same')(x)

  res = Add()([res, shortcut])
  res = ReLU()(res)

  return res

def residual_block_small(x, filters):
  #first CNN layer:
  res = Conv2D(filters=filters, kernel_size=(1, 1), strides=(1, 1), padding='same')(x)
  #second CNN layer:
  res = Conv2D(filters=filters, kernel_size=(3, 2), strides=(1, 1), padding='same')(res)
  res = BatchNormalization()(res)
  res = ReLU()(res)

  shortcut = x
  if x.shape[-1] != filters:
    shortcut = Conv2D(filters=filters, kernel_size=(1, 1), strides=(1, 1), padding='same')(x)

  res = Add()([res, shortcut])
  res = ReLU()(res)

  return res


#Defining the feature processing block:
#adds a dense layer with 80 neurons:

def feature_processing_block(x):
  x = Flatten()(x)
  x = Dense(80)(x)
  x = ReLU()(x)
  x = Dropout(0.5)(x)
  return x

# Defining the decision block:
def decision_block(x, num_outputs, activation_function):
  x = Dense(num_outputs)(x)
  x = tf.keras.layers.Activation(activation_function)(x)
  return x


#Now building the full neural network:

def build_model(input_shape,
                num_outputs,
                activation_function,
                block_type='residual',
                **kwargs):
  input_tensor = Input(shape=input_shape)

  # First Residual Block with 16 filters
  if block_type == 'residual':
      x = residual_block(input_tensor, filters=16)
  elif block_type == 'residual_small':
      x = residual_block_small(input_tensor, filters=16)
  else:
      x = normal_block(input_tensor, filters=16)

  # Feature Processing Block
  x = feature_processing_block(x)

  # Decision Block
  output_tensor = decision_block(x, num_outputs, activation_function)

  model = Model(inputs=input_tensor, outputs=output_tensor)

  return model