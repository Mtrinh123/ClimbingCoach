using ClimbingCoach.Api;

var builder = WebApplication.CreateBuilder(args);
// The web app runs on a different port in development, so allow its origin
var webOrigin = builder.Configuration["WebOrigin"] ?? "http://localhost:5173";
builder.Services.AddCors(o => o.AddDefaultPolicy(p => p.WithOrigins(webOrigin).AllowAnyHeader().WithMethods("POST")));

var app = builder.Build();
app.UseCors();

app.MapGet("/", () => "Climbing Coach API");

// Takes body points from the browser (never the video) and returns coaching tips
app.MapPost("/analyze", (AnalyzeRequest req) =>
    req.Frames is null || req.Frames.Count == 0 || req.Frames.Count > 2000 || req.Width <= 0 || req.Height <= 0
        ? Results.BadRequest("Send 1 to 2000 frames and the video's width and height.")
        : Results.Ok(Coach.Analyze(req)));

app.Run();
