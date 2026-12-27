#:project Research/Research.csproj
#:property PublishAot=false
using MatrixResearch;

var options = new Options(args);
int degree = options.Number("degree", 10, 2);
string? export = options.Text("export");
options.Finish();
new Deformations().Intrinsic(degree, export);
