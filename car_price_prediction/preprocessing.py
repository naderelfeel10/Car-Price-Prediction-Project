import pandas as pd
from sklearn.model_selection import train_test_split

def preprocess_train_val(train_set, val_set):

    train_set = train_set[train_set['Engine Cylinders'] != 0]
    val_set   = val_set[val_set['Engine Cylinders'] != 0]

    # remove extreme outliers (based on train quantile)
    mpg_threshold = train_set['highway MPG'].quantile(0.90)
    train_set = train_set[train_set['highway MPG'] < mpg_threshold]
    val_set   = val_set[val_set['highway MPG'] < mpg_threshold]

    # drop NaNs for important numeric features
    for col in ['Engine Cylinders', 'Number of Doors', 'Engine HP']:
        train_set = train_set.dropna(subset=[col])
        val_set   = val_set.dropna(subset=[col])

    # ========== Train ========== #
    y_train = train_set['MSRP']
    X_train = train_set.drop(columns=['MSRP']).copy()

    X_train['Market Category'] = X_train['Market Category'].fillna("missing")

    # statistics from train
    Make_value_counts = X_train['Make'].value_counts()
    avg_price_per_company = train_set.groupby('Make')['MSRP'].mean()

    Model_value_counts = X_train['Model'].value_counts()
    avg_price_per_model = train_set.groupby('Model')['MSRP'].mean()

    fuel_dummies = pd.get_dummies(X_train['Engine Fuel Type'], prefix='Fuel')

    Transmission_dummies = pd.get_dummies(X_train['Transmission Type'], prefix='transmission')
    avg_price_per_trans_type = train_set.groupby('Transmission Type')['MSRP'].mean()

    driven_wheel_value_counts = X_train['Driven_Wheels'].value_counts()
    avg_price_per_wheels = train_set.groupby('Driven_Wheels')['MSRP'].mean()
    wheel_dummies = pd.get_dummies(X_train['Driven_Wheels'], prefix='wheel_type')

    # Market Category
    market_dummies = X_train['Market Category'].str.get_dummies(sep=',')
    avg_price_per_marked_cat = train_set.groupby('Market Category')['MSRP'].mean()

    vehicle_size_dummies = pd.get_dummies(X_train['Vehicle Size'], prefix='vehicle_size')
    avg_price_per_vehicle_size = train_set.groupby('Vehicle Size')['MSRP'].mean()

    vehicle_style_value_counts = X_train['Vehicle Style'].value_counts()
    avg_price_per_vehicle_style = train_set.groupby('Vehicle Style')['MSRP'].mean()

    # apply dummies to train
    X_train = pd.concat([X_train, fuel_dummies, Transmission_dummies, wheel_dummies,
                         market_dummies, vehicle_size_dummies], axis=1)

    X_train['make_freq'] = X_train['Make'].map(Make_value_counts).fillna(0)
    X_train['make_avg_price'] = X_train['Make'].map(avg_price_per_company).fillna(y_train.mean())

    X_train['model_freq'] = X_train['Model'].map(Model_value_counts).fillna(0)
    X_train['model_avg_price'] = X_train['Model'].map(avg_price_per_model).fillna(y_train.mean())

    X_train['trans_avg_price'] = X_train['Transmission Type'].map(avg_price_per_trans_type).fillna(y_train.mean())

    X_train['wheel_freq'] = X_train['Driven_Wheels'].map(driven_wheel_value_counts).fillna(0)
    X_train['wheel_avg_price'] = X_train['Driven_Wheels'].map(avg_price_per_wheels).fillna(y_train.mean())

    X_train['market_cat_avg_price'] = X_train['Market Category'].map(avg_price_per_marked_cat).fillna(y_train.mean())

    X_train['vehicle_size_avg_price'] = X_train['Vehicle Size'].map(avg_price_per_vehicle_size).fillna(y_train.mean())

    X_train['Vehicle Style Freq'] = X_train['Vehicle Style'].map(vehicle_style_value_counts).fillna(0)
    X_train['vehicle_style_avg_price'] = X_train['Vehicle Style'].map(avg_price_per_vehicle_style).fillna(y_train.mean())

    X_train_numeric = X_train.select_dtypes('number')


    # ========== Validation ========== #
    y_val = val_set['MSRP']
    X_val = val_set.drop(columns=['MSRP']).copy()
    X_val['Market Category'] = X_val['Market Category'].fillna("missing")

    # Make
    X_val['make_freq'] = X_val['Make'].map(Make_value_counts).fillna(0)
    X_val['make_avg_price'] = X_val['Make'].map(avg_price_per_company).fillna(y_train.mean())

    # Model
    X_val['model_freq'] = X_val['Model'].map(Model_value_counts).fillna(0)
    X_val['model_avg_price'] = X_val['Model'].map(avg_price_per_model).fillna(y_train.mean())

    # Fuel
    fuel_dummies_val = pd.get_dummies(X_val['Engine Fuel Type'], prefix='Fuel')
    fuel_dummies_val = fuel_dummies_val.reindex(columns=fuel_dummies.columns, fill_value=0)
    X_val = pd.concat([X_val, fuel_dummies_val], axis=1)

    # Transmission
    Transmission_dummies_val = pd.get_dummies(X_val['Transmission Type'], prefix='transmission')
    Transmission_dummies_val = Transmission_dummies_val.reindex(columns=Transmission_dummies.columns, fill_value=0)
    X_val = pd.concat([X_val, Transmission_dummies_val], axis=1)
    X_val['trans_avg_price'] = X_val['Transmission Type'].map(avg_price_per_trans_type).fillna(y_train.mean())

    # Driven Wheels
    X_val['wheel_freq'] = X_val['Driven_Wheels'].map(driven_wheel_value_counts).fillna(0)
    X_val['wheel_avg_price'] = X_val['Driven_Wheels'].map(avg_price_per_wheels).fillna(y_train.mean())

    wheel_dummies_val = pd.get_dummies(X_val['Driven_Wheels'], prefix='wheel_type')
    wheel_dummies_val = wheel_dummies_val.reindex(columns=wheel_dummies.columns, fill_value=0)
    X_val = pd.concat([X_val, wheel_dummies_val], axis=1)

    # Market Category
    market_dummies_val = X_val['Market Category'].str.get_dummies(sep=',')
    market_dummies_val = market_dummies_val.reindex(columns=market_dummies.columns, fill_value=0)
    X_val = pd.concat([X_val, market_dummies_val], axis=1)
    X_val['market_cat_avg_price'] = X_val['Market Category'].map(avg_price_per_marked_cat).fillna(y_train.mean())

    # Vehicle Size
    vehicle_size_dummies_val = pd.get_dummies(X_val['Vehicle Size'], prefix='vehicle_size')
    vehicle_size_dummies_val = vehicle_size_dummies_val.reindex(columns=vehicle_size_dummies.columns, fill_value=0)
    X_val = pd.concat([X_val, vehicle_size_dummies_val], axis=1)
    X_val['vehicle_size_avg_price'] = X_val['Vehicle Size'].map(avg_price_per_vehicle_size).fillna(y_train.mean())

    # Vehicle Style
    X_val['Vehicle Style Freq'] = X_val['Vehicle Style'].map(vehicle_style_value_counts).fillna(0)
    X_val['vehicle_style_avg_price'] = X_val['Vehicle Style'].map(avg_price_per_vehicle_style).fillna(y_train.mean())

    X_val_numeric = X_val.select_dtypes('number')

    # align columns
    X_val_numeric = X_val_numeric.reindex(columns=X_train_numeric.columns, fill_value=0)


    return X_train_numeric, y_train, X_val_numeric, y_val