
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from uvicorn import run as app_run

from typing import Optional

# Importing constants and pipeline modules
from src.constants import APP_HOST, APP_PORT
from src.pipline.prediction_pipeline import VehicleData, VehicleDataClassifier
from src.pipline.training_pipeline import TrainPipeline


# Initialize FastAPI application
app = FastAPI()


# Mount static directory
app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)


# Initialize Jinja2 templates
templates = Jinja2Templates(directory="templates")


# Configure CORS
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# DataForm class to handle incoming form data
class DataForm:

    def __init__(self, request: Request):

        self.request = request

        self.Gender: Optional[int] = None
        self.Age: Optional[int] = None
        self.Driving_License: Optional[int] = None
        self.Region_Code: Optional[float] = None
        self.Previously_Insured: Optional[int] = None
        self.Annual_Premium: Optional[float] = None
        self.Policy_Sales_Channel: Optional[float] = None
        self.Vintage: Optional[int] = None
        self.Vehicle_Age_lt_1_Year: Optional[int] = None
        self.Vehicle_Age_gt_2_Years: Optional[int] = None
        self.Vehicle_Damage_Yes: Optional[int] = None


    async def get_vehicle_data(self):

        form = await self.request.form()

        self.Gender = form.get("Gender")
        self.Age = form.get("Age")
        self.Driving_License = form.get("Driving_License")
        self.Region_Code = form.get("Region_Code")
        self.Previously_Insured = form.get("Previously_Insured")
        self.Annual_Premium = form.get("Annual_Premium")
        self.Policy_Sales_Channel = form.get("Policy_Sales_Channel")
        self.Vintage = form.get("Vintage")
        self.Vehicle_Age_lt_1_Year = form.get("Vehicle_Age_lt_1_Year")
        self.Vehicle_Age_gt_2_Years = form.get("Vehicle_Age_gt_2_Years")
        self.Vehicle_Damage_Yes = form.get("Vehicle_Damage_Yes")


# --------------------------------------------------
# GET ROUTE: Render homepage
# --------------------------------------------------

@app.get("/", tags=["authentication"])
async def index(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="vehicledata.html",
        context={
            "context": "Rendering"
        }
    )


# --------------------------------------------------
# GET ROUTE: Trigger model training
# --------------------------------------------------

@app.get("/train")
async def trainRouteClient():

    try:

        train_pipeline = TrainPipeline()

        train_pipeline.run_pipeline()

        return Response(
            content="Training successful!!!",
            media_type="text/plain"
        )

    except Exception as e:

        return Response(
            content=f"Error Occurred! {e}",
            status_code=500,
            media_type="text/plain"
        )


# --------------------------------------------------
# POST ROUTE: Make vehicle insurance prediction
# --------------------------------------------------

@app.post("/")
async def predictRouteClient(request: Request):

    try:

        # Retrieve form data
        form = DataForm(request)

        await form.get_vehicle_data()


        # Create VehicleData object
        vehicle_data = VehicleData(

            Gender=form.Gender,
            Age=form.Age,
            Driving_License=form.Driving_License,
            Region_Code=form.Region_Code,
            Previously_Insured=form.Previously_Insured,
            Annual_Premium=form.Annual_Premium,
            Policy_Sales_Channel=form.Policy_Sales_Channel,
            Vintage=form.Vintage,
            Vehicle_Age_lt_1_Year=form.Vehicle_Age_lt_1_Year,
            Vehicle_Age_gt_2_Years=form.Vehicle_Age_gt_2_Years,
            Vehicle_Damage_Yes=form.Vehicle_Damage_Yes

        )


        # Convert input data into DataFrame
        vehicle_df = vehicle_data.get_vehicle_input_data_frame()


        # Initialize prediction model
        model_predictor = VehicleDataClassifier()


        # Make prediction
        value = model_predictor.predict(
            dataframe=vehicle_df
        )[0]


        # Interpret prediction
        status = "Response-Yes" if value == 1 else "Response-No"


        # Render HTML page with prediction result
        return templates.TemplateResponse(

            request=request,
            name="vehicledata.html",
            context={
                "context": status
            }

        )


    except Exception as e:

        return Response(
            content=f"Prediction Error: {str(e)}",
            status_code=500,
            media_type="text/plain"
        )


# --------------------------------------------------
# Main entry point
# --------------------------------------------------

if __name__ == "__main__":

    app_run(
        app,
        host=APP_HOST,
        port=APP_PORT
    )
