using Biblioteca.Models;
using Microsoft.EntityFrameworkCore;
using Microsoft.ML;
using Microsoft.ML.Trainers;

public class RecommenderTrainer(
    LibraryContext db, IWebHostEnvironment env)
{
    public async Task<(double Rmse, int Count)> TrainAsync()
    {
        var ratings = await db.Rating.AsNoTracking()
            .Select(r => new BookRating
            {
                UserId = r.ReaderId,
                BookId = r.BookID,
                Rating = r.Stars
            }).ToListAsync();

        var ml = new MLContext(seed: 1);

        IDataView data = ml.Data.LoadFromEnumerable(ratings);

        var split = ml.Data.TrainTestSplit(
            data, testFraction: 0.2);

        // Configuratia castigatoare C1
        var options = new MatrixFactorizationTrainer.Options
        {
            MatrixColumnIndexColumnName = "UserKey",
            MatrixRowIndexColumnName = "BookKey",
            LabelColumnName = "Label",
            NumberOfIterations = 20,
            ApproximationRank = 16
        };

        var pipeline = ml.Transforms.Conversion
            .MapValueToKey("UserKey", "UserId")
            .Append(ml.Transforms.Conversion
                .MapValueToKey("BookKey", "BookId"))
            .Append(ml.Recommendation()
                .Trainers.MatrixFactorization(options));

        // Model pentru evaluarea performantei
        ITransformer evaluationModel =
            pipeline.Fit(split.TrainSet);

        var m = ml.Regression.Evaluate(
            evaluationModel.Transform(split.TestSet));

        // Model final antrenat pe toate evaluarile
        ITransformer finalModel = pipeline.Fit(data);

        // Salvarea modelului pentru inferenta
        ml.Model.Save(finalModel, data.Schema,
            Path.Combine(env.ContentRootPath,
                "MLModels", "BookRecommender.zip"));

        return (m.RootMeanSquaredError, ratings.Count);
    }
}