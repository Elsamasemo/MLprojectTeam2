import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler, TargetEncoder
import NeuralNetworkConfig as config
import variants as V



def load_variant(out_dir, name):
    options = dict(keep_default_na=False, na_values=[], low_memory=False,
                   dtype={col: str for col in config.TEXT_COLUMNS})
    train = pd.read_csv(out_dir / f"{name}_train.csv", **options)
    test = pd.read_csv(out_dir / f"{name}_test.csv", **options)
    return train, test

def choose_target_transform(options):
    if config.TRANSFORMES:
        if options.get("log_target"):
            return "log"
        else:
            return "sqrt"
    else:
        return "none"
    
def transform_target(y,pref):
    if pref=="log":
        return np.log1p(y)
    elif pref=="sqrt":
        return np.sqrt(y)   
    return y

def undo_target_transform(y,pref):
    if pref=="log":
        return np.expm1(y)
    elif pref=="sqrt":
        return np.square(np.clip(y, 0, None))
    return y

def split_columns(df):
    text_cols = [col for col in df.columns if pd.api.types.is_string_dtype(df[col])]
    binary_cols=[col for col in df.columns if set(df[col].dropna().unique())=={0,1}]
    numeric_cols=[col for col in df.columns if not col in text_cols and not col in binary_cols]
    return text_cols, binary_cols, numeric_cols

def apply_feature_transforms(train , test ,numeric_cols,varient_name):
    for col in config.LOG_COLS:
        if col in numeric_cols:
            train[col]=np.log1p(train[col])
            test[col]=np.log1p(test[col])
    for col in config.SQRT_COLS:
        if col in numeric_cols:
            train[col]=np.sqrt(train[col])
            test[col]=np.sqrt(test[col])

def target_encoding(train,test,text_cols,target_col,state=None):
    #encoder=TargetEncoder(cols=text_cols, smoothing="auto",random_state=SEED,cv=5)
    encoder = TargetEncoder(
        smooth="auto",#smooth target encoding values
        cv=5,
        random_state=config.SEED,
        target_type="continuous"
    )
    train_ENCODED=pd.DataFrame(encoder.fit_transform(train[text_cols],target_col), columns=text_cols)#fit learns the relathionship betwenen categorical data and target
    test_ENCODED=pd.DataFrame(encoder.transform(test[text_cols]), columns=text_cols)
    if state is not None:   # ADDED
        state["encoder"] = encoder

    return train_ENCODED,test_ENCODED


def prepare_features(train,test,variant_name,y_trainTrans,options,state=None):
    #1 drop non-feature columns
    train=train.drop(columns=config.NON_FEATURE_COLUMNS,errors="ignore").reset_index(drop=True)
    test=test.drop(columns=config.NON_FEATURE_COLUMNS,errors="ignore").reset_index(drop=True)
    text_cols, binary_cols, numeric_cols = split_columns(train)
    if state is not None:
        state["features"] = list(train.columns)
        state["text_cols"] = text_cols
        state["binary_cols"] = binary_cols
        state["numeric_cols"] = numeric_cols
        # Save medians for missing numeric values
        state["medians"] = {#used in gui for missing data
            col: pd.to_numeric(train[col], errors="coerce").median()
            for col in numeric_cols + binary_cols
        }
        if config.TRANSFORMES:
            state["log_cols"] = [
            c for c in config.LOG_COLS if c in numeric_cols
        ]
            state["sqrt_cols"] = [
            c for c in config.SQRT_COLS if c in numeric_cols
        ]
        else:
            state["log_cols"] = []
            state["sqrt_cols"] = []

    
    #2 transform features
    if config.TRANSFORMES:
        apply_feature_transforms(train, test, numeric_cols, variant_name)
    targetEncoded_cols =[col for col in options.get("target_encode",[]) if col in text_cols]
    if targetEncoded_cols:
        train_ENCODED,test_ENCODED=target_encoding(train,test,targetEncoded_cols,y_trainTrans,state)
    else:
        train_ENCODED=pd.DataFrame(index=train.index)#empty array
        test_ENCODED=pd.DataFrame(index=test.index)
    
    train_num=pd.concat([train[numeric_cols],train_ENCODED],axis=1)#add horizontlly cols
    test_num=pd.concat([test[numeric_cols],test_ENCODED],axis=1)
    train_parts,test_parts=[],[]
    #3 scale numeric features
    if train_num.shape[1]>0:#at least one numeric column
        Scaler =StandardScaler()
        if state is not None:   # for saving
            state["scaler"] = Scaler
        train_parts.append( Scaler.fit_transform(train_num))#get mean and standerd deviation fro  data
        test_parts.append( Scaler.transform(test_num))
        # add binary features as is
    if binary_cols:
        train_parts.append(train[binary_cols].to_numpy())
        test_parts.append(test[binary_cols].to_numpy())
    # one hot encoding for text features that are not target encoded
    onehot_cols=[col for col in text_cols if col not in targetEncoded_cols]
    if onehot_cols:
        train_dummies = pd.get_dummies(train[onehot_cols], dtype=float)#column for each categoty
        test_dummies = pd.get_dummies(test[onehot_cols], dtype=float)
        test_dummies = test_dummies.reindex(columns=train_dummies.columns, fill_value=0.0)
        #This forces the test columns to match training exactly. Missing columns are added filled with 0
        if state is not None:
            #ths dummy clums for each category in the one hot encoded columns
            state["dummies"] = train_dummies.columns
        train_parts.append(train_dummies.to_numpy())
        test_parts.append(test_dummies.to_numpy())
    if state is not None:   # ADDED
        state.update(targetEncoded_cols=targetEncoded_cols, onehot_cols=onehot_cols)

    return np.hstack(train_parts), np.hstack(test_parts)#puts all features back togyhther
#network#
def train_and_predict(X_train, y_train, X_test, state=None):
    y_mean, y_std = y_train.mean(), y_train.std()
    model = MLPRegressor(**config.NETWORK)
    model.fit(X_train, (y_train - y_mean) / y_std)
    if state is not None:   # ADDED
        state["price"]=(model, y_mean, y_std)
    predictions = model.predict(X_test)*y_std + y_mean
    return np.clip(predictions, 0, None)
#for two stage varients 
def predict_zero_propablity(X_train, y_train, X_test, state=None):
    is_zero = (y_train == 0)
    model = MLPClassifier(**config.NETWORK)
    model.fit(X_train, is_zero)
    zero_column = list(model.classes_).index(True)#index of the the learned classas (true/false) which column is true / false
    if state is not None:   # ADDED
        state["zero_model"] = model
    return model.predict_proba(X_test)[:, zero_column]#retuen propbality that adr is zero

def score(y_true, y_pred):
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred))}

def run_variant(name, opts, train, test,state=None):
    """Train on `train`, predict `test`, return RMSE / MAE / R2 in real ADR units."""
    y_train = train["ADR"].to_numpy(float)
    y_test = test["ADR"].to_numpy(float)

    # 1) target transform and features
    kind = choose_target_transform(opts)
    y_train_t = transform_target(y_train, kind)
    X_train, X_test = prepare_features(train, test,  name, y_train_t, opts,state=state)

    # 2) predict
    if opts.get("two_stage"):
        # price model trained on non-zero rows, times the chance ADR is not zero
        nonzero = y_train > 0
        price_t = train_and_predict(X_train[nonzero], y_train_t[nonzero], X_test, state=state)
        price = undo_target_transform(price_t, kind)
        p_zero = predict_zero_propablity(X_train, y_train, X_test, state=state)
        predictions = (1 - p_zero) * price
    else:
        pred_t = train_and_predict(X_train, y_train_t, X_test,state=state)
        predictions = undo_target_transform(pred_t, kind)

    # 3) optional hard rule: force 0 where your zero rule says so
    if opts.get("zero_rule"):
        predictions = np.where(V.zero_rule_mask(test).to_numpy(), 0.0, predictions)

    if state is not None:   # ADDED
        state.update(kind=kind, two_stage=bool(opts.get("two_stage")),
                     zero_rule=V.zero_rule_mask if opts.get("zero_rule") else None)

    # 4) score against the real, untransformed ADR
    result = score(y_test, predictions)
    #temp
    if state is not None:
        state["test_predictions"] = predictions.copy()
    return result

   # ADDED: save the model for the GUI.  Run once for the variant + hyperparameters you chose.
def export_for_gui(name, opts, train, test, gui_name="nn"):
    import sys; sys.path.append(r"C:\Users\user\ML\MLprojectTeam2\Frontend\server")      
    from nn_bundle import NNPredictor
    from model_export import dump_bundle, make_schema
    state = {}
    result = run_variant(name, opts, train, test, state)          # same call as always, plus state
    predictor = NNPredictor(state)
    dump_bundle(predictor, state["features"], make_schema(train[state["features"]]), gui_name, variant=name)
    return result, predictor

    