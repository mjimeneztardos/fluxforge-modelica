model Decay
  parameter Real rate=1;
  output Real x(start=1,fixed=true);
equation
  der(x)=-rate*x;
end Decay;
