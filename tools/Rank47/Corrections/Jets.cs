#:project Research/Research.csproj
#:property PublishAot=false
using MatrixResearch;

var options = new Options(args);
int degree = options.Number("degree", 16, 2), mixed = options.Number("mixed", 8);
string? export = options.Text("export");
options.Finish();
new Deformations().Jets(degree, mixed, export);
